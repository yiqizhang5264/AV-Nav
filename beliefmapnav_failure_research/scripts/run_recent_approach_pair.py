"""Run a bounded, paired, full-policy revocation-timing pilot with exact Qwen request replay."""
import argparse
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time
import urllib.request

from build_episode_index import checksum
from run_aa_sentinel import CONDA, indexed, write_json
from supervise_aa_wave import save
from supervise_closed_loop_gate import cmd_out, command_for_service, launch, stop_process, used_kib


UID = "bxsVRursffK:81"
CAP = 88
LIMIT_S = 900
LIMIT_KIB = 1310720
PORTS = {"sam": 16583, "yolov7": 16584}
WRAPPER = """
import runpy,sys
from pathlib import Path
scripts, reference, dest, arm, cap = sys.argv[1:6]
sys.path.insert(0, scripts)
from recent_approach_qwen import install
install(Path(dest), Path(reference))
script = str(Path(scripts) / 'recent_approach_gate.py')
sys.argv = [script, dest, arm, cap, *sys.argv[6:]]
runpy.run_path(script,run_name='__main__')
"""


def service_ready(port, route):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/{route}", method="OPTIONS")
    try:
        with urllib.request.urlopen(req, timeout=2) as resp:
            return "POST" in resp.headers.get("Allow", "")
    except OSError:
        return False


def run(root, out, gpu):
    prior = root / "experiments/aa_wave1_20261203_01"
    reference = root / "experiments/matched_handoff_prefix_20261203_01/arms/ep81"
    scripts = Path(__file__).resolve().parent
    policy = prior / "runtime"
    if root not in out.parents or scripts.parents[1] != out / "harness":
        raise ValueError("Select an independent run and its fixed checkout")
    commit = cmd_out(["git", "-C", str(out / "harness"), "rev-parse", "HEAD"])
    if cmd_out(["git", "-C", str(out / "harness"), "status", "--porcelain", "--untracked-files=no"]):
        raise ValueError("Modified harness")
    row = indexed(root, UID, "matched_handoff")
    source_manifest = prior / "source_manifest.json"
    for rel, expected in json.loads(source_manifest.read_text())["files"].items():
        if checksum(policy / rel) != expected:
            raise ValueError(f"Changed policy file {rel}")
    free_mib = int(cmd_out(["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.free",
                            "--format=csv,noheader,nounits"]))
    if free_mib < 20000 or shutil.disk_usage(out).free < 2 * 1024**3:
        raise RuntimeError("Insufficient pilot resource headroom")
    if not service_ready(14181, "gdino"):
        raise RuntimeError("Historical DINO endpoint is unavailable")
    for port in PORTS.values():
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", port))
    start = time.time()
    deadline = start + LIMIT_S
    plan = dict(uid=UID, gpu=gpu, ports=PORTS, step_cap=CAP, wall_seconds=LIMIT_S,
                output_limit_kib=LIMIT_KIB, gpu_free_before_mib=free_mib, commit=commit,
                source_manifest_sha256=checksum(source_manifest), source_root=str(policy),
                qwen_reference=str(reference), start=start, deadline=deadline,
                arms=["control", "treatment"], seeds={"numpy_habitat":100,"cupy":100,"pythonhash":100},
                rule="First eligible near-limit event, at most three extra decisions, no forced STOP")
    write_json(out / "plan.json", plan)
    services = out / "services"
    services.mkdir()
    env = dict(os.environ, **json.loads((prior / "plan.json").read_text())["env"])
    env.update(CUPY_SEED="100", PYTHONHASHSEED="100", OPENAI_API_KEY="local-dummy",
               OPENAI_BASE_URL="http://127.0.0.1:1/v1", SAM_PORT=str(PORTS["sam"]),
               YOLOV7_PORT=str(PORTS["yolov7"]), PYTHONDONTWRITEBYTECODE="1")
    processes, active = [], None
    status = dict(state="starting", completed=[], active=None)

    def remaining():
        size = sum(used_kib(p) for p in [services, out/"control", out/"treatment"] if p.exists())
        if time.time() >= deadline or size > LIMIT_KIB or any(p.poll() is not None for p in processes):
            raise RuntimeError("Pilot time, output, or service boundary reached")
        return max(1, int(deadline - time.time()))

    def timed(cmd):
        return ["timeout", "--signal=TERM", "--kill-after=8s", f"{remaining()}s", *cmd]

    try:
        for name, port in PORTS.items():
            cmd, cwd, senv, meta = command_for_service(name, prior/"services", services, plan)
            proc = launch(timed(cmd), cwd, senv, services / (name + ".log"))
            processes.append(proc)
            write_json(services / (name+".json"), dict(meta, physical_gpu=gpu, pid=proc.pid, port=port))
        while not (service_ready(PORTS["sam"], "mobile_sam") and service_ready(PORTS["yolov7"], "yolov7")):
            remaining()
            if time.time() - start > 150:
                raise RuntimeError("Local perception services did not become ready")
            time.sleep(2)
        for arm in plan["arms"]:
            status.update(state="running", active=arm)
            save(out/"status.json", status)
            dest = out / arm
            selector = [str(CONDA), str(scripts/"run_aa_sentinel.py"), str(root), UID, str(dest),
                        "--cohort", "matched_handoff", "--arm", "A0", "--gpu", str(gpu),
                        "--policy-root", str(policy)]
            with (out / (arm+"_selection.log")).open("xb") as f:
                subprocess.run(selector, env=env, stdout=f, stderr=f, timeout=min(remaining(),110), check=True)
            old = json.loads((dest/"launch.json").read_text())
            hist = json.loads((dest/"historical_runtime.json").read_text())
            work = dest/"workspace"
            wenv = dict(env, CUDA_VISIBLE_DEVICES=str(gpu),
                        PYTHONPATH=os.pathsep.join([str(work)] + [p for p in hist["paths"] if p]),
                        BMN_AA_POLICY_ROOT=str(policy), BELIEFMAPNAV_DISABLE_THINKING="1",
                        BELIEFMAPNAV_SAM2_WEIGHTS=str(Path(row["source_root"])/"data/sam2.1_b.pt"),
                        start_split=row["global_index"], end_split=str(int(row["global_index"])+1),
                        gpu_id="0", gpu_num="1", HYDRA_FULL_ERROR="1", result_path=str(dest))
            options = old["argv"][old["argv"].index("habitat_baselines.test_episode_count=1"):]
            cmd = [str(CONDA), "-u", "-c", WRAPPER, str(scripts), str(reference), str(dest),
                   arm, str(CAP), *options]
            write_json(dest/"pilot_launch.json", dict(uid=UID, arm=arm, gpu=gpu, commit=commit, argv=cmd,
                      policy_sha256=old["policy_sha256"], cwd=str(work)))
            active = launch(timed(cmd), work, wenv, dest/"worker.log")
            while active.poll() is None:
                remaining()
                time.sleep(3)
            if active.returncode or not (dest/"end.json").is_file():
                raise RuntimeError(f"Incomplete {arm}: {active.returncode}")
            status["completed"].append(arm)
        status.update(state="completed", active=None)
    except BaseException as exc:
        status.update(state="failed", reason=str(exc))
        raise
    finally:
        if active is not None:
            stop_process(active)
        for proc in reversed(processes):
            stop_process(proc)
        status.update(finished=time.time(), owned_services_exited=all(p.poll() is not None for p in processes))
        save(out/"status.json", status)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--gpu", type=int, required=True)
    args = parser.parse_args()
    run(args.root.resolve(), args.out.resolve(), args.gpu)
