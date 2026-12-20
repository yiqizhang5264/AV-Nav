"""Local Qwen endpoint for controlled replay with byte-exact request matching.

Usage: ch4_receipt_chat.py OUT MODEL CACHE_DIR --start 7 --end 24 [--cuda]
Only the selected inclusive range of historical calls is read. A miss, or
disagreement among answers to an identical request, invokes the live model.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import time
from types import FunctionType

import ch4_local_chat as chat


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_receipts(folder, start, end):
    by_request = {}
    manifest = []
    for i in range(start, end + 1):
        path = folder / f'call_{i:03}.json'
        raw = path.read_bytes()
        row = json.loads(raw)
        key = row['request_sha']
        reply = row['reply']
        if not re.fullmatch('[a-f0-9]{64}', key) or reply['model'] != chat.MODEL:
            raise ValueError(f'Unexpected request digest or model in {path}')
        choices = reply['choices']
        if len(choices) != 1 or not isinstance(choices[0]['message']['content'], str):
            raise ValueError(f'Invalid answer in {path}')
        # IDs and creation times differ across calls. Require all choice fields
        # to agree, including the exact generated text and finish reason.
        answer = json.dumps(choices, sort_keys=True, allow_nan=False, ensure_ascii=False)
        info = dict(file=str(path), sha256=sha(raw), request_sha=key,
                    choices_sha256=sha(answer.encode()))
        manifest.append(info)
        by_request.setdefault(key, []).append((info, row))
    return by_request, manifest


class DeviceProcessor:
    """Keep the upstream decoding code intact and move all tensor inputs together."""
    def __init__(self, proc, device):
        self.proc = proc
        self.tokenizer = proc.tokenizer
        self.device = device

    def apply_chat_template(self, *args, **kwargs):
        return self.proc.apply_chat_template(*args, **kwargs).to(self.device)


class ReceiptEngine:
    def __init__(self, model, receipts, cuda):
        self.model = model
        self.receipts = receipts
        self.cuda = cuda
        self.live = None

    def generate(self, raw, num):
        start = time.monotonic()
        key = sha(raw)
        candidates = self.receipts.get(key, [])
        sources = [info for info, _ in candidates]
        if len({s['choices_sha256'] for s in sources}) == 1:
            info, old = candidates[0]
            print(num, 'exact receipt', info['file'], flush=True)
            return dict(old, cache_hit=True, cache_status='exact', cache_file=info['file'],
                        cache_sources=sources, original_seconds=old.get('seconds'),
                        seconds=time.monotonic()-start, inference_backend='receipt')
        why = 'disagreement' if sources else 'miss'
        backend = 'cuda' if self.cuda else 'cpu'
        print(num, why, key, 'running', backend, flush=True)
        if self.live is None:
            engine = chat.Engine(self.model)
            if self.cuda:
                engine.net.to('cuda:0')
                engine.proc = DeviceProcessor(engine.proc, next(engine.net.parameters()).device)
            self.live = engine
        record = self.live.generate(raw, num)
        if record['request_sha'] != key:
            raise RuntimeError('Unexpected inference request digest')
        return dict(record, cache_hit=False, cache_status=why, cache_sources=sources,
                    inference_backend=backend, total_seconds=time.monotonic()-start)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('out', 'model', 'cache_dir'):
        p.add_argument(key, type=lambda s: Path(s).resolve())
    p.add_argument('--start', type=int, required=True)
    p.add_argument('--end', type=int, required=True)
    p.add_argument('--cuda', action='store_true', help='Use only physical GPU 3 on a miss')
    a = p.parse_args()
    if not 1 <= a.start <= a.end:
        p.error('Require 1 <= start <= end')
    if a.out.exists() or a.cache_dir in a.out.parents or a.model in a.out.parents:
        p.error('OUT must be new and outside CACHE_DIR and MODEL')
    os.environ.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='3' if a.cuda else '')
    os.environ.setdefault('OMP_NUM_THREADS', '16')
    receipts, manifest = read_receipts(a.cache_dir, a.start, a.end)

    def save(path, data):
        if path.name == 'plan.json':
            data = dict(data, backend='cuda' if a.cuda else 'cpu',
                        physical_gpu=3 if a.cuda else None, lazy=True,
                        upstream_script=data['script'], script=sha(Path(__file__).read_bytes()),
                        receipt_rule='SHA256(raw HTTP body), identical reply.choices',
                        cache_dir=str(a.cache_dir), start=a.start, end=a.end, receipts=manifest)
        chat.save(path, data)

    # Use a private globals mapping for the original server main. Its handler,
    # payload format and exclusive writes remain unchanged, even in other imports.
    scope = dict(chat.main.__globals__, save=save,
                 Engine=lambda model: ReceiptEngine(model, receipts, a.cuda))
    server = FunctionType(chat.main.__code__, scope)
    server(a.out, a.model)


if __name__ == '__main__':
    main()
