"""Couple identical seeded Qwen draws across the two arms of one registered episode."""
import hashlib
import json
import os
import time
from pathlib import Path


def install(folder, output):
    import fcntl
    from openai.resources.chat.completions import Completions
    from openai.types.chat import ChatCompletion

    root = Path(folder)
    root.mkdir(parents=True, exist_ok=True)
    audit = (output / "pilot_qwen_draws.jsonl").open("x", buffering=1)
    native = Completions.create

    def create(client, *args, **kwargs):
        if args or "seed" not in kwargs or kwargs.get("stream"):
            raise ValueError("Expected a seeded non-streaming paired Qwen request")
        payload = json.dumps(kwargs, sort_keys=True, ensure_ascii=False,
                             separators=(",", ":"), allow_nan=False)
        key = hashlib.sha256(payload.encode()).hexdigest()
        response_file = root / (key + ".json")
        started = time.monotonic()
        with (root / (key + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            hit = response_file.exists()
            if hit:
                stored = json.loads(response_file.read_text())
                response = ChatCompletion(**stored["response"])
                measured = stored["inference_s"]
            else:
                begin_call = time.monotonic()
                response = native(client, **kwargs)
                measured = time.monotonic() - begin_call
                item = dict(response=response.model_dump(mode="json"),
                            inference_s=measured)
                stage = response_file.with_suffix(f".{os.getpid()}.tmp")
                with stage.open("x") as stream:
                    json.dump(item, stream, allow_nan=False)
                os.replace(stage, response_file)
        answer = response.choices[0].message.content or ""
        audit.write(json.dumps(dict(key=key, seed=kwargs["seed"], reused=hit,
                                    answer_sha256=hashlib.sha256(answer.encode()).hexdigest(),
                                    inference_s=measured, elapsed_s=time.monotonic()-started)) + "\n")
        return response

    Completions.create = create
