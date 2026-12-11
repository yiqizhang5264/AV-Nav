"""Record actual RGB-D/action prefixes and couple request seeds across native policy arms."""
from collections import Counter
import hashlib
import inspect
import json
import os
import time
from urllib.parse import urlparse

import numpy as np


def hash_tensor(tensor):
    array=np.ascontiguousarray(tensor.detach().cpu().numpy())
    h=hashlib.sha256()
    h.update(str((array.dtype.str,array.shape)).encode())
    h.update(memoryview(array).cast("B"))
    return h.hexdigest()


def install(out,uid):
    from openai.resources.chat.completions import Completions
    from vlfm.policy.habitat_policies import HabitatMixin
    if urlparse(os.environ["OPENAI_BASE_URL"]).hostname!="127.0.0.1":
        raise ValueError("Paired diagnostics require the local Qwen service")
    actions=(out/"prefix.jsonl").open("x",buffering=1)
    calls=(out/"draws.jsonl").open("x",buffering=1)
    occurrences=Counter()
    native_call=Completions.create
    native_act=HabitatMixin.act
    step=0
    def create(client,*args,**kwargs):
        if args or "seed" in kwargs or kwargs.get("stream"):
            raise ValueError("Unsupported change to the registered deployment request")
        request=hashlib.sha256(json.dumps(kwargs,sort_keys=True,separators=(",",":"),
                                 ensure_ascii=False,allow_nan=False).encode()).hexdigest()
        count=occurrences[request]
        occurrences[request]+=1
        seed=int.from_bytes(hashlib.sha256(f"{uid}/100/{request}/{count}".encode()).digest()[:4],"big")>>1
        start=time.monotonic()
        frame=inspect.currentframe().f_back
        caller=dict(module=frame.f_globals.get("__name__"),function=frame.f_code.co_name)
        del frame
        try:
            response=native_call(client,**kwargs,seed=seed)
        except Exception as error:
            with (out/"failed_requests.jsonl").open("a") as f:
                f.write(json.dumps(dict(t=step,request=request,occurrence=count,seed=seed,
                       caller=caller,error_type=type(error).__name__,elapsed_s=time.monotonic()-start))+"\n")
            raise
        content=response.choices[0].message.content or ""
        calls.write(json.dumps(dict(t=step,request=request,occurrence=count,seed=seed,
            model=response.model,caller=caller,answer_sha256=hashlib.sha256(content.encode()).hexdigest(),
            elapsed_s=time.monotonic()-start))+"\n")
        return response
    def act(policy,observations,*args,**kwargs):
        nonlocal step
        start=time.monotonic()
        before={key:hash_tensor(observations[key]) for key in ("rgb","depth","gps","compass") if key in observations}
        gps=(observations["gps"].reshape(-1).detach().cpu().tolist() if "gps" in observations else None)
        result=native_act(policy,observations,*args,**kwargs)
        actions.write(json.dumps(dict(t=step,pre=before,gps=gps,action=int(result.actions.item()),
            elapsed_s=time.monotonic()-start))+"\n")
        step+=1
        return result
    Completions.create=create
    HabitatMixin.act=act
