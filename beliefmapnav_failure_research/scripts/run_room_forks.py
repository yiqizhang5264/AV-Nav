"""Launch the four bounded, consecutive Habitat evaluations in one fixed worktree."""
import argparse
import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from run_aa_sentinel import CONDA, indexed, write_json
from build_episode_index import checksum
from room_fork_policy import CASES, HASHES, instrument, read_tape


def footprint(root):
    return int(subprocess.check_output(["du","-sk",str(root)], text=True).split()[0]) * 1024


def status(out, **fields):
    tmp = out/"status.tmp"
    tmp.write_text(json.dumps(fields,indent=2))
    tmp.replace(out/"status.json")


def supervise(root, batch, deadline, child, ordered, condition, gpu):
    harness = Path(__file__).resolve().parents[2]
    if root not in batch.parents or batch not in harness.parents:
        raise RuntimeError("run and fixed worktree must be inside the research area")
    if not (batch/"services/ready.json").is_file():
        raise RuntimeError("selected vision services are not ready")
    if not child.startswith("policy_forks") or Path(child).name!=child:
        raise ValueError("invalid new output name")
    out = batch/child
    out.mkdir()
    policy = root/"experiments/aa_wave1_20261203_01/runtime"
    prior = policy.parent
    manifest = json.loads((prior/"source_manifest.json").read_text())["files"]
    for f, expected in manifest.items():
        if checksum(policy/f)!=expected:
            raise ValueError(f"policy runtime changed: {f}")
    for module in HASHES:
        instrument(policy/(module.replace(".","/")+".py"), module)
    for uid in CASES:
        read_tape(root,uid)
    scripts = Path(__file__).parent
    order=[("p53SfW6mjZe:91","original"),("p53SfW6mjZe:91","bedroom"),
           ("p53SfW6mjZe:50","original"),("p53SfW6mjZe:50","bedroom")]
    if ordered:
        if len(ordered)!=len(set(ordered)):
            raise ValueError("duplicate planned conditions")
        order=[next((uid,arm) for uid,arm in order if f"{uid.split(':')[1]}_{arm}"==name)
               for name in ordered]
    env=dict(os.environ, **{})
    env.update(json.loads((prior/"plan.json").read_text())["env"])
    device_before = subprocess.check_output(["nvidia-smi","-i",str(gpu),"--query-gpu=name,memory.free,utilization.gpu",
                                               "--format=csv,noheader,nounits"],text=True).strip()
    if int(device_before.split(",")[1]) < 20480:
        raise RuntimeError("chosen evaluation GPU has less than 20 GiB of headroom")
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), CUPY_SEED="100", PYTHONHASHSEED="100",
               OPENAI_BASE_URL="http://127.0.0.1:16660/v1", OPENAI_API_KEY="local-dummy",
               SAM_PORT="16683", YOLOV7_PORT="16684", GROUNDING_DINO_PORT="14181",
               PYTHONDONTWRITEBYTECODE="1", BELIEFMAPNAV_DISABLE_THINKING="1",
               OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
    env["BMN_ROOM_FORK_CONDITION"]=condition
    commit=subprocess.check_output(["git","-C",str(harness),"rev-parse","HEAD"], text=True).strip()
    write_json(out/"plan.json",dict(order=order, deadline_epoch=deadline,
               deadline_local=datetime.datetime.fromtimestamp(deadline).isoformat(),
               combined_bytes_limit=4*1024**3, gpu=gpu, device_before=device_before, commit=commit, policy_root=str(policy),
               service_ports={"qwen":16660,"dino":14181,"sam":16683,"yolo":16684},
               hashes=HASHES, approved_batch=str(batch), start_epoch=time.time(), condition=condition,
               protocol="commit until 0.5m arrival, non-exploration takeover, or native exploration PointNav STOP; common remaining 500-step episode budget"))
    completed=[]
    def within():
        if time.time()>=deadline: raise TimeoutError("approved wall time")
        if footprint(batch)>4*1024**3: raise RuntimeError("approved storage bound")
    state="starting"
    try:
        for uid,arm in order:
            within()
            name=f"ep{uid.split(':')[1]}_{arm}"
            d=out/name
            row=indexed(root,uid,"room_forks")
            state=name
            status(out,state="preflight",active=name,completed=completed)
            with (out/(name+"_prepare.log")).open("xb") as log:
                subprocess.run([str(CONDA),str(scripts/"run_aa_sentinel.py"),str(root),uid,str(d),
                     "--cohort","room_forks","--arm","A0","--gpu",str(gpu),"--policy-root",str(policy)],
                     env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=150)
            launch=json.loads((d/"launch.json").read_text())
            hist=json.loads((d/"historical_runtime.json").read_text())
            work=d/"workspace"
            sample_cfg=launch["argv"][launch["argv"].index("habitat_baselines.test_episode_count=1"):]
            worker=[str(CONDA),"-u",str(scripts/"room_fork_policy.py"),str(root),str(d),uid,arm,*sample_cfg]
            wenv=dict(env,PYTHONPATH=os.pathsep.join([str(work),*[p for p in hist["paths"] if p]]),
                      BMN_AA_POLICY_ROOT=str(policy),BELIEFMAPNAV_SAM2_WEIGHTS=str(Path(row["source_root"])/"data"/"sam2.1_b.pt"),
                      result_path=str(d), start_split=row["global_index"], end_split=str(int(row["global_index"])+1),
                      gpu_id="0",gpu_num="1",HYDRA_FULL_ERROR="1")
            write_json(d/"fork_launch.json",dict(cmd=worker,commit=commit,cwd=str(work),gpu=gpu))
            with (d/"worker.log").open("xb") as log:
                proc=subprocess.Popen(worker,cwd=work,env=wenv,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                status(out,state="running",active=name,worker_pid=proc.pid,completed=completed)
                try:
                    while proc.poll() is None:
                        within()
                        time.sleep(5)
                finally:
                    if proc.poll() is None:
                        os.killpg(proc.pid,signal.SIGTERM)
                        try: proc.wait(10)
                        except subprocess.TimeoutExpired:
                            os.killpg(proc.pid,signal.SIGKILL)
                            proc.wait()
            if proc.returncode:
                raise RuntimeError(f"recoverable worker error for {name}, exit {proc.returncode}")
            events=[json.loads(line) for line in (d/"fork.jsonl").read_text().splitlines()]
            if not events or events[-1]["event"]!="end": raise RuntimeError("incomplete decision log")
            completed.append(dict(name=name,**events[-1]))
        status(out,state="completed",active=None,completed=completed)
    except BaseException as exc:
        status(out,state="interrupted",active=state,completed=completed,error=repr(exc))
        raise


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("batch",type=Path)
    p.add_argument("--deadline",type=float,required=True)
    p.add_argument("--output",default="policy_forks")
    p.add_argument("--arms",nargs="+",choices=["91_original","91_bedroom","50_original","50_bedroom"])
    p.add_argument("--condition",choices=["strict","historical_xy_when_missing"],default="strict")
    p.add_argument("--gpu",type=int,choices=[0,3],default=3)
    a=p.parse_args()
    supervise(a.root.resolve(),a.batch.resolve(),a.deadline,a.output,a.arms,a.condition,a.gpu)
