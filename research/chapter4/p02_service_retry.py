"""Observe one P0-2 scheduler. Retry only a released service's verified startup OOM."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


REV = "73db709943924ac6a47d6a028782b1580460c53d"


def read(path):
    return json.loads(path.read_text())


def startup_oom(log, services):
    lines = log.read_text(errors="replace").splitlines()
    if not lines:
        return False
    match = re.fullmatch(r"RuntimeError: Service startup exited\. Inspect (.+) and its supervisor log", lines[-1])
    if not match:
        return False
    folder = Path(match[1])
    if folder.parent != services or not re.fullmatch(r"renew_(qwen|vision)_\d+", folder.name):
        return False
    if (folder / "ready.json").exists() or not (folder / "released.json").is_file():
        return False
    if not any(line.startswith("LEASE ") and line.endswith(" " + str(folder)) for line in lines):
        return False
    for path in folder.glob("*/service.log"):
        message = path.read_text(errors="replace").lower()
        if "cuda out of memory" in message or "on startup is less than desired gpu memory utilization" in message:
            return True
    return False


def validate(out, session):
    original = read(out / "launch_supervisor.json")
    proto = read(out / "protocol.json")
    args = original["argv"]
    if original["commit"] != REV or session["argv"] != args or session["cwd"] != original["cwd"]:
        raise ValueError("Scheduler provenance changed")
    cwd = Path(original["cwd"])
    if subprocess.check_output(["git", "-C", str(cwd), "rev-parse", "HEAD"], text=True).strip() != REV:
        raise ValueError("Checkout changed")
    if subprocess.check_output(["git", "-C", str(cwd), "status", "--porcelain"]):
        raise ValueError("Scheduler worktree is not clean")
    if args != ["/home/zyq/miniconda3/envs/vlfm/bin/python", "-u",
                str(cwd / "research/chapter4/run_online_surface_pilot.py"),
                str(out / "registration.json"), str(out.parent / "ch4_live_20261211_a"), str(out),
                "--development-cohorts", str(out.parent / "ch4_20261211_split/cohorts_v1")]:
        raise ValueError("Unexpected queue")
    if (proto["commit"] != REV or proto["development_offsets"] != list(range(16))
            or hashlib.sha256((out / "registration.json").read_bytes()).hexdigest() != proto["registry_sha"]):
        raise ValueError("Development protocol changed")


def monitor(resume):
    out = resume.parent
    session = read(resume / "launch.json")
    validate(out, session)
    lock = (out / "service_retry.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    pid, log = session["pid"], resume / "supervisor.log"
    child = None
    for attempt in range(4):
        print("observing", pid, log, time.time(), flush=True)
        while (child.poll() is None if child else Path(f"/proc/{pid}").is_dir()):
            if (out / "complete.json").exists() or (out / "pause.request").exists():
                return
            time.sleep(20)
        if attempt == 3 or not startup_oom(log, out.parent / "ch4_live_20261211_a"):
            return
        delay = 300 * (2 ** attempt)
        print("verified service startup OOM, backoff in seconds", delay, time.time(), flush=True)
        time.sleep(delay)
        if (out / "complete.json").exists() or (out / "pause.request").exists():
            return
        validate(out, session)
        with (out / "run.lock").open("r") as gate:
            fcntl.flock(gate, fcntl.LOCK_EX | fcntl.LOCK_NB)
        log = resume / f"retry_{time.time_ns()}.log"
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
        env.pop("CH4_RENDER_PHYSICAL_GPU", None)
        with log.open("xb") as stream:
            child = subprocess.Popen(session["argv"], cwd=session["cwd"], env=env,
                                     stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        pid = child.pid


if __name__ == "__main__":
    monitor(Path(sys.argv[1]).resolve())
