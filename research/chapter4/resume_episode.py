"""Reserve one new immutable source_pair attempt or reuse a verified completion.

On Linux, callers create a slot for one frozen (source row, arm, environment,
seed, cap). They implement launch(path) with the existing single-episode
runner, which expects the attempt output directory not to exist yet.
"""
import hashlib
import json
import os
from pathlib import Path
import uuid


def canonical_hash(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


REQUIRED_SPEC={"scene","row_index","raw_episode_id","category","split","row_sha256","shard_sha256",
               "canonical_episode_sha256","arm","step_budget","seed","runner_commit","policy_sha256",
               "runtime_sha256","source_manifest_sha256","service_revision_sha256","output_mode","adapter_sha256"}
EVIDENCE=("identity.json","launch.json","exit.json","outcome.json","final_result.txt","hydra_overrides.json","worker.log")
ADAPTER_EVIDENCE=("output_counters.json","output_worker.json","service_generation.json","hydra/.hydra/config.yaml")


def verify_frozen(path,spec):
    if not REQUIRED_SPEC.issubset(spec):raise ValueError("Incomplete trial specification")
    for field in ("row_sha256","shard_sha256","canonical_episode_sha256","policy_sha256","runtime_sha256",
                  "source_manifest_sha256","service_revision_sha256","adapter_sha256"):
        value=spec[field]
        if not isinstance(value,str) or len(value)!=64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError("Invalid specification hash "+field)
    if not all((path/name).is_file() for name in EVIDENCE):raise ValueError("Missing required evidence")
    def read(n):return json.loads((path/n).read_bytes())
    identity,launch,done,out=[read(n) for n in EVIDENCE[:4]]
    for k in ("scene","row_index","raw_episode_id","category","split"):
        if identity[k]!=spec[k]:raise ValueError("Wrong executed "+k)
    if identity["shard_sha256"]!=spec["shard_sha256"] or identity["episode_sha256"]!=spec["canonical_episode_sha256"]:
        raise ValueError("Wrong executed dataset")
    expected=dict(arm=spec["arm"],step_budget=spec["step_budget"],commit=spec["runner_commit"],policy_sha256=spec["policy_sha256"],
                  runtime=spec["runtime_sha256"],source_manifest=spec["source_manifest_sha256"])
    if any(launch.get(k)!=v for k,v in expected.items()):raise ValueError("Wrong runner/configuration")
    if done.get("returncode")!=0 or done.get("cap")!=spec["step_budget"] or done.get("arm")!=spec["arm"]:
        raise ValueError("Worker failed or changed")
    actions=out["actions"];cap=spec["step_budget"]
    if not 0<len(actions)==out["steps"]<=cap or out["truncated_protocol"]!=(cap!=500):raise ValueError("Incomplete action trace")
    if out["identity"]!=f'{spec["scene"]}:{spec["row_index"]}' or hashlib.sha256(bytes(actions)).hexdigest()!=out["action_sha256"]:
        raise ValueError("Changed outcome identity or action sequence")
    metrics=out["metrics"]["metrics"]
    if metrics["success"] not in (0,1) or not 0<=metrics["spl"]<=1:raise ValueError("Invalid native metrics")
    return {name:file_hash(path/name) for name in (*EVIDENCE,*ADAPTER_EVIDENCE) if (path/name).is_file()}


def reserve_run(slot,spec,launch):
    """launch(path,spec) must enforce seed and generation; return its observed metadata.

    A killed worker leaves an unsealed attempt. The next invocation retains
    it and reserves a new directory. A damaged previously sealed run stops
    with an integrity error so the caller can investigate.
    """
    import fcntl
    slot=Path(slot);slot.mkdir(parents=True,exist_ok=True)
    fingerprint=canonical_hash(spec)
    with (slot/"slot.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        plan=slot/"spec.json"
        if plan.exists():
            if json.loads(plan.read_bytes())!=spec:raise ValueError("Slot configuration or dataset changed")
        else:
            if not REQUIRED_SPEC.issubset(spec):raise ValueError("Incomplete trial specification")
            atomic_json(plan,spec)
        receipt=slot/"completed.json"
        if receipt.exists():
            record=json.loads(receipt.read_bytes())
            if record["spec_sha256"]!=fingerprint:raise ValueError("Invalid completion fingerprint")
            name=record["attempt"]
            if not name.startswith("attempt_") or not name[8:].isdecimal():raise ValueError("Invalid completion path")
            path=slot/name
            if verify_frozen(path,spec)!=record["files"]:raise ValueError("Completed trial evidence changed")
            if record["observed_runtime"]!=observed(spec):raise ValueError("Wrong sealed runtime")
            return "reused",path
        old=[int(p.name[8:]) for p in slot.glob("attempt_*") if p.name[8:].isdecimal()]
        path=slot/f"attempt_{max(old,default=0)+1:04d}"
        actual=launch(path,spec)
        if actual!=observed(spec):raise ValueError("Environment, seed or output adapter differs from the frozen trial")
        files=verify_frozen(path,spec)
        atomic_json(receipt,dict(spec_sha256=fingerprint,attempt=path.name,files=files,observed_runtime=actual))
        return "ran",path


def observed(spec):
    return {k:spec[k] for k in ("seed","service_revision_sha256","output_mode","adapter_sha256","row_sha256")}


def atomic_json(path,obj):
    tmp=path.parent/(path.name+"."+uuid.uuid4().hex+".tmp")
    with tmp.open("x",encoding="utf8") as f:
        json.dump(obj,f,sort_keys=True,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)
    fd=os.open(path.parent,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)
