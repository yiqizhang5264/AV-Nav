"""Run the verified Qwen backend only while this trial's isolated proxy needs it."""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time


def listening(port):
    with socket.socket() as sock:
        sock.settimeout(.3)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def stop(proc):
    if proc is not None and proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(12)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def run(launch_file, output, deadline, physical_gpu):
    original = json.loads(launch_file.read_text())
    cmd = original["cmd"]
    if (original["port"] != 16662 or original["order"] != "PCI_BUS_ID" or
        cmd[cmd.index("--served-model-name")+1] != "Qwen/Qwen3.5-9B" or
        Path(cmd[0]).parent.parent.name != "strive-qwen"):
        raise ValueError("Unexpected model manifest")
    gpu = str(physical_gpu) if physical_gpu is not None else original["visible_devices"]
    output.mkdir(exist_ok=False)
    (output/"launch.json").write_text(json.dumps({"reference":str(launch_file),"physical_gpu":gpu,
                                  "deadline":deadline,"port":16662,"cmd":cmd},indent=2))
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=gpu,
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_CACHE_ROOT=str(output/"cache"),
               LD_LIBRARY_PATH=str(Path(cmd[0]).parent.parent/"lib")+":"+os.environ.get("LD_LIBRARY_PATH",""))
    proc = None
    started = 0
    try:
        while time.time() < deadline and not (output/"STOP").exists():
            active = bool(subprocess.check_output(
                ["ss","-Htn","state","established","(","sport","=",":16660",")"],text=True).strip())
            if active:
                last_demand = time.monotonic()
                if proc is None and not listening(16662):
                    free = int(subprocess.check_output(["nvidia-smi","-i",gpu,
                        "--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True))
                    if free >= 24700:
                        started += 1
                        with (output/f"engine_{started}.log").open("xb") as log:
                            proc = subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,
                                env=env,stdin=subprocess.DEVNULL,start_new_session=True)
                        print(time.time(), "start", started, proc.pid, free, flush=True)
            if proc is not None and proc.poll() is not None:
                print(time.time(), "failed", started, proc.returncode, flush=True)
                proc = None
                time.sleep(10)
            if proc is not None and time.monotonic()-last_demand >= 150:
                stop(proc)
                proc = None
                print(time.time(), "idle_release", started, flush=True)
            time.sleep(2)
    finally:
        stop(proc)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--deadline",type=float,required=True)
    p.add_argument("--gpu",type=int)
    a=p.parse_args()
    run(a.manifest,a.output,a.deadline,a.gpu)
