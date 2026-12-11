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
            if not Path(f"/proc/{pid}/cmdline").exists() or not any(
                re.search(r":"+str(port)+r"\s",s) and f"pid={pid}," in s for s in sockets):
                verified=False;break
        if verified:return folder
    raise RuntimeError("No live generation matches pinned service settings in "+str(expected))
