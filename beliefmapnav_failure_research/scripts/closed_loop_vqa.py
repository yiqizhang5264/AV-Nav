"""Couple local Qwen draws across the two arms without saving request images."""
from collections import Counter
import hashlib
import json
import os
from urllib.parse import urlparse


def install(directory, arm, uid, recorder):
    from openai.resources.chat.completions import Completions
    from openai.types.chat import ChatCompletion

    url=urlparse(os.environ["OPENAI_BASE_URL"])
    if url.hostname!="127.0.0.1" or url.scheme!="http":
        raise ValueError("The paired evaluation uses only its dedicated loopback model service")
    path=directory/"qwen_draws.jsonl"
    records={}
    if arm=="treatment":
        reference=directory.parent/(directory.name.rsplit("_",1)[0]+"_control")/path.name
        with reference.open(encoding="utf-8") as src:
            for line in src:
                row=json.loads(line)
                key=(row["request_sha256"],row["occurrence"])
                if row["uid"]!=uid or key in records:
                    raise ValueError("Invalid reference draw stream")
                records[key]=row
    path.touch(exist_ok=False)
    calls=Counter()
    original=Completions.create
    def create(client, *args, **kwargs):
        if args or kwargs.get("stream") or kwargs["model"]!=os.environ["BELIEFMAPNAV_LLM_MODEL"]:
            raise ValueError("Unexpected paired VQA call")
        canonical=json.dumps(kwargs,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(",",":")).encode()
        digest=hashlib.sha256(canonical).hexdigest()
        occurrence=calls[digest]
        calls[digest]+=1
        key=(digest,occurrence)
        # Each distinct request/occurrence gets the same exogenous sampling seed
        # in both arms. The baseline itself makes every request against Qwen.
        seed=int.from_bytes(hashlib.sha256(f"{uid}/100/{digest}/{occurrence}".encode()).digest()[:4],"big")>>1
        if "seed" in kwargs:
            raise ValueError("The frozen worker now has its own request seed")
        pre_branch=recorder.gate.first is None
        if arm=="treatment" and pre_branch and key in records:
            response=ChatCompletion.model_validate(records[key]["response"])
            source="identical_prebranch_request"
        else:
            response=original(client,**kwargs,seed=seed)
            source="local_qwen"
        row=dict(uid=uid,request_sha256=digest,occurrence=occurrence,seed=seed,source=source,
                 pre_branch=pre_branch,response=response.model_dump(mode="json"))
        with path.open("a",encoding="utf-8") as out:
            out.write(json.dumps(row,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n")
        return response
    Completions.create=create
