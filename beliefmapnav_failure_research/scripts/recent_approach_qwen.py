"""Replay logged Qwen message content only for byte-identical, in-order requests."""
import hashlib
import json
import re
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def recorded_contents(path):
    """Read the deployed print('answer nomal: ', answer) followed by a policy log line."""
    contents = []
    active = None
    lines = path.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        if line.startswith(("answer nomal:  ", "answer choose:  ")):
            if active is not None:
                raise ValueError(f"Unterminated Qwen message before worker line {i + 1}")
            active = [line.split(":  ", 1)[1]]
        elif active is not None:
            active.append(line)
        if active is not None and re.fullmatch(r"(?:\*\*Answer:\*\*|Answer:)\s*(?:yes|no)\s*",
                                               active[-1], re.IGNORECASE):
            if i + 1 >= len(lines) or not lines[i + 1].startswith(("update the object map", "ignore the detection")):
                raise ValueError(f"Ambiguous end of Qwen message at worker line {i + 1}")
            contents.append("\n".join(active))
            active = None
    if active is not None:
        raise ValueError("Worker log ends in an incomplete Qwen message")
    return contents


class Replay:
    def __init__(self, dest, ref):
        self.ref = Path(ref)
        self.log = Path(dest) / "recent_approach_qwen.jsonl"
        source = self.ref / "worker.log"
        self.contents = recorded_contents(source)
        self.calls = [json.loads(line) for line in (self.ref / "qwen_calls.jsonl").read_text().splitlines()]
        if len(self.calls) != len(self.contents) or not self.calls:
            raise ValueError(f"Reference Qwen request and printed-answer counts disagree: {ref}")
        for call in self.calls:
            if not all(re.fullmatch("[0-9a-f]{64}", str(call.get(k, "")))
                       for k in ("request_sha256", "response_sha256")):
                raise ValueError("Invalid reference request or response fingerprint")
        self.used = 0
        self.log.touch(exist_ok=False)

    def answer(self, kwargs):
        request = json.dumps(kwargs, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        key = digest(request.encode("utf-8"))
        seq = self.used
        expected = self.calls[seq] if seq < len(self.calls) else None
        matched = expected is not None and expected["request_sha256"] == key
        record = dict(ordinal=seq, request_sha256=key, matched=matched,
                      expected_sha256=expected["request_sha256"] if expected else None)
        if matched:
            content = self.contents[seq]
            record.update(content_sha256=digest(content.encode("utf-8")),
                          reference_envelope_sha256=expected["response_sha256"])
        with self.log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        if not matched:
            raise RuntimeError(f"Unsupported Qwen request at ordinal {seq} ({key}); no matching reference draw")
        self.used += 1
        return key, content


def install(dest, ref):
    """Install in the worker process, before the OpenAI client makes a call."""
    from openai.resources.chat.completions import Completions
    from openai.types.chat import ChatCompletion

    replay = Replay(dest, ref)

    def create(client, *args, **kwargs):
        if args or kwargs.get("stream"):
            raise RuntimeError("Unsupported positional or streaming Qwen call")
        key, content = replay.answer(kwargs)
        # The policy consumes choices[0].message.content. Envelope metadata was
        # not archived and is explicitly identified as reconstructed here.
        return ChatCompletion.model_validate(dict(id="archived-content-" + key, created=0,
            model=kwargs["model"], object="chat.completion",
            choices=[dict(index=0, finish_reason="stop", message=dict(role="assistant", content=content))]))

    Completions.create = create
    return replay
