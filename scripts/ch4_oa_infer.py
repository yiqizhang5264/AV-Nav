"""One Orient Anything model per child process, one unpadded detector crop per line.

Launch with the isolated PYTHONPATH from docs/oa_paired/README.md. Read the
ready record, then send {"id": 1, "path": "/absolute/crop.png"} and read
one JSON result. Optional "logits": true returns all 360 azimuth logits.
Close stdin to release the model. Do not merge stderr with stdout.
"""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", choices=("v1", "v2"))
    ap.add_argument("--root", type=Path,
                    default=Path("/home/zyq/AV-Nav/runs/ch4_orient_paired_20261219a"))
    args = ap.parse_args()
    root = args.root.resolve()
    # Keep library prints, including native calls to stdout, off the protocol pipe.
    out = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

    def send(**fields):
        print(json.dumps(dict(model=args.model, **fields), allow_nan=False),
              file=out, flush=True)

    start = time.perf_counter()
    try:
        import oa_predict as oa

        oa.torch.manual_seed(425)
        oa.np.random.seed(425)
        oa.torch.set_grad_enabled(False)
        predict, params = oa.make_net(root, args.model)
        oa.torch.cuda.synchronize()
    except Exception as exc:
        send(ready=False, error=repr(exc))
        raise
    send(ready=True, seed=425, parameters=params, root=str(root),
         setup_seconds=time.perf_counter() - start,
         weights=oa.MODEL[args.model][0], upstream=oa.MODEL[args.model][1],
         predictor_sha=oa.sha(Path(oa.__file__)), torch=oa.torch.__version__,
         transformers=oa.transformers.__version__, cuda=oa.torch.version.cuda,
         gpu=oa.torch.cuda.get_device_name(),
         gpu_index=os.environ.get("CUDA_VISIBLE_DEVICES"), python=sys.executable)
    for line in sys.stdin:
        request_id = None
        try:
            request = json.loads(line)
            request_id = request.get("id")
            data = Path(request["path"]).read_bytes()
            with oa.Image.open(io.BytesIO(data)) as im:
                if im.format != "PNG":
                    raise ValueError("expected an unpadded PNG crop")
                pic = im.convert("RGB")
            start = time.perf_counter()
            result, logits = predict(pic)
            oa.torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start) * 1000
            if request.get("logits"):
                result["logits"] = logits.tolist()
            send(ok=True, id=request_id, sha=hashlib.sha256(data).hexdigest(),
                 size=pic.size, ms=elapsed,
                 peak_GiB=oa.torch.cuda.max_memory_allocated() / 2**30, **result)
        except Exception as exc:
            send(ok=False, id=request_id, error=repr(exc))
    out.close()


if __name__ == "__main__":
    main()
