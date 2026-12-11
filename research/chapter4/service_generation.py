"""Resolve an already-running lease to the same launch commands, weights, ports and sources."""
import hashlib
import json
from pathlib import Path
import re
import subprocess


def immutable_services(folder):
    plan=json.loads((folder/"plan.json").read_bytes())
    keys=("port","gpu","cmd","model","launch_source","module_sha","weight_sha","weights","module")
    return {k:{name:r[name] for name in keys if name in r} for k,r in plan["ports"].items()}


def immutable_hash(folders):
    parts=[immutable_services(f) for f in folders]
    raw=json.dumps(parts,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def resolve_service(expected):
    exp=immutable_services(expected)
    # Other services occasionally occupy a reused port. Bind PID and socket
    # from the OS, then separately compare the launch/weight identities.
    sockets=subprocess.check_output(["ss","-H","-ltnp"],text=True).splitlines()
    candidates=[expected,*sorted(expected.parent.glob("renew_*"),reverse=True)]
    for folder in candidates:
        if not (folder/"ready.json").is_file() or not (folder/"plan.json").is_file() or (folder/"released.json").is_file():continue
        if immutable_services(folder)!=exp:continue
        ports=json.loads((folder/"plan.json").read_bytes())["ports"]
        verified=True
        for rec in ports.values():
            pid,port=int(rec["pid"]),int(rec["port"])
            listeners=[int(q) for s in sockets if re.search(r":"+str(port)+r"\s",s) for q in re.findall(r"pid=(\d+),",s)]
            if not Path(f"/proc/{pid}/cmdline").exists() or not any(is_descendant(listener,pid) for listener in listeners):
                verified=False;break
        if verified:return folder
    raise RuntimeError("No live generation matches pinned service settings in "+str(expected))


def is_descendant(process,parent):
    # The lease PID can be the service supervisor. Require the actual
    # listening process to be that PID or one of its living children.
    seen=set()
    while process>1 and process not in seen:
        if process==parent:return True
        seen.add(process)
        try:status=Path(f"/proc/{process}/status").read_text()
        except FileNotFoundError:return False
        match=re.search(r"^PPid:\s*(\d+)",status,re.MULTILINE)
        if not match:return False
        process=int(match[1])
    return False
