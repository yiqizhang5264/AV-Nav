"""Local-only CPU endpoint for the single live policy. One in-flight request, no response cache."""
import base64
import hashlib
import io
import json
import os
import sys
import time
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from importlib.metadata import version

MODEL = 'Qwen/Qwen3.5-9B'


def save(path, obj):
    with path.open('x') as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, allow_nan=False)


def messages(body):
    from PIL import Image
    result = []
    images = []
    for message in body['messages']:
        content = message['content']
        if isinstance(content, str):
            result.append(message)
            continue
        parts = []
        for part in content:
            if part['type'] == 'text':
                parts.append(part)
            elif part['type'] == 'image_url':
                url = part['image_url']['url']
                header, data = url.split(',', 1)
                if header not in ('data:image/png;base64', 'data:image/jpeg;base64') or len(images) >= 3:
                    raise ValueError('expected at most three inline images')
                raw = base64.b64decode(data, validate=True)
                images.append(hashlib.sha256(raw).hexdigest())
                with Image.open(io.BytesIO(raw)) as pic:
                    parts.append(dict(type='image', image=pic.convert('RGB')))
            else:
                raise ValueError('part')
        result.append(dict(role=message['role'], content=parts))
    return result, images


class Engine:
    def __init__(self, path):
        import torch
        import xgrammar as xgr
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
        self.proc = AutoProcessor.from_pretrained(path, local_files_only=True)
        self.net = Qwen3_5ForConditionalGeneration.from_pretrained(
            path, dtype=torch.bfloat16, local_files_only=True, attn_implementation='sdpa').eval()
        ids = self.net.generation_config.eos_token_id
        self.stop = [ids] if isinstance(ids, int) else ids
        self.compiler = xgr.GrammarCompiler(xgr.TokenizerInfo.from_huggingface(
            self.proc.tokenizer, vocab_size=self.net.config.text_config.vocab_size, stop_token_ids=self.stop))

    def generate(self, raw, num):
        import torch
        import xgrammar as xgr
        body = json.loads(raw)
        if body['model'] != MODEL or body.get('stream') or body.get('chat_template_kwargs', {}).get('enable_thinking', True):
            raise ValueError('unexpected model or mode')
        seed = body['seed']
        torch.manual_seed(seed)
        temp = float(body.get('temperature', 1.))
        grammar = body.get('response_format', {}).get('json_schema')
        processors = []
        if grammar:
            if temp or seed:
                raise ValueError('structured review decoding parameters')
            compiled = self.compiler.compile_json_schema(grammar['schema'])
            processors.append(xgr.contrib.hf.LogitsProcessor(compiled))
        msg, images = messages(body)
        batch = self.proc.apply_chat_template([msg], tokenize=True, add_generation_prompt=True,
                      enable_thinking=False, return_dict=True, return_tensors='pt')
        n = batch.input_ids.shape[1]
        limit = min(8192-n, body.get('max_tokens', 8192))
        opts = dict(do_sample=temp > 0)
        if temp:
            opts.update(temperature=temp, top_p=body.get('top_p', 1.), top_k=0)
        kind = grammar['name'] if grammar else 'native'
        print(time.ctime(), num, kind, 'input', n, 'images', len(images), flush=True)
        start = time.monotonic()
        with torch.inference_mode():
            ids = self.net.generate(**batch, max_new_tokens=limit, use_cache=True,
                                    logits_processor=processors, **opts)[0, n:].tolist()
        text = self.proc.tokenizer.decode(ids, skip_special_tokens=True)
        finish = 'stop' if set(ids).intersection(self.stop) else 'length'
        reply = dict(id=f'chatcmpl-local-{num}', object='chat.completion', created=int(time.time()), model=MODEL,
                     choices=[dict(index=0, finish_reason=finish, message=dict(role='assistant', content=text))])
        return dict(request_sha=hashlib.sha256(raw).hexdigest(), images=images, seed=seed, temperature=temp,
                    kind=kind, seconds=time.monotonic()-start, input_tokens=n, completion_tokens=len(ids), reply=reply)


class Handler(BaseHTTPRequestHandler):
    def send_json(self, obj, status=200):
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path != '/v1/models':
            return self.send_error(404)
        self.send_json(dict(data=[dict(id=MODEL)]))

    def do_POST(self):
        if self.path != '/v1/chat/completions':
            return self.send_error(404)
        srv = self.server
        srv.n += 1
        try:
            size = int(self.headers['Content-Length'])
            if not 0 < size < 12*1024**2:
                raise ValueError('invalid request length')
            record = srv.engine.generate(self.rfile.read(size), srv.n)
            save(srv.out / f'call_{srv.n:03}.json', record)
            self.send_json(record['reply'])
        except Exception:
            traceback.print_exc()
            save(srv.out / f'error_{srv.n:03}.json', dict(error=traceback.format_exc()))
            self.send_json(dict(error='local inference failed'), 500)


def main(out, model):
    out.mkdir(exist_ok=False)
    # A replacement lease can reuse this experiment's own loopback port.
    with HTTPServer(('127.0.0.1', int(os.environ.get('CH4_LOOPBACK_PORT', '0'))), Handler) as srv:
        port = srv.server_port
        srv.engine = Engine(model)
        srv.n = 0
        srv.out = out
        srv.timeout = 2
        save(out/'plan.json', dict(port=port, model=str(model), python=sys.executable, dtype='bf16', backend='cpu',
             script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), threads=os.environ['OMP_NUM_THREADS'],
             packages={k:version(k) for k in ['transformers','huggingface_hub','torch','xgrammar']}))
        save(out/'ready.json', dict(env=dict(OPENAI_BASE_URL=f'http://127.0.0.1:{port}/v1', BELIEFMAPNAV_LLM_MODEL=MODEL)))
        while not (out/'release.request').exists():
            srv.handle_request()
        save(out/'released.json', dict(t=time.time(), requests=srv.n))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
