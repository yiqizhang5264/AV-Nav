"""Register the 2,000 historical identities and run a resumable canonical baseline, one GPU-lock turn per episode."""
import argparse
from collections import Counter,defaultdict,deque
import datetime
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

from resume_episode import canonical_hash,file_hash,atomic_json,verify_frozen,observed
from service_generation import immutable_hash,resolve_service


COHORT_SHA="3834ee81c7e0597bf0ce7d52e8839569a13a190234396619df10305a50dc0be5"
RUNNER_COMMIT="52dd9ab7574fceead2595aa9de979be52eae987a"
POLICY_SHA="c2e2e89429adff7d9dff88646612b09a66606cde574fae798d9b31e24f3d7a0d"
FIRST=(0,9,34)
BASE=Path("/home/zyq/AV-Nav/runs")
LIVE=BASE/"ch4_live_20261211_a"
ROOT=Path("/home/zyq/BeliefMapNav-repro/beliefmapnav_failure_research")
COHORT=BASE/"ch4_20261211_split/cohorts_v1/historical_discovery.jsonl"
RUNNER=BASE/"worktrees/ch4-52dd9ab/research/chapter4/source_pair.py"
SERVICES=[LIVE/"qwen04",LIVE/"vision03"]
LOCK=LIVE/".ch4_policy_gpu3.lock"
DEPLOY=Path("/home/zyq/BeliefMapNav-repro/c9800d0-gpu0-vqa-v2-fa7d56b")


def read(p):return json.loads(p.read_bytes())


def timestamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()


def append(path,data):
    with path.open("a") as f:
        f.write(json.dumps(dict(utc=timestamp(),**data),allow_nan=False)+"\n")
        f.flush();os.fsync(f.fileno())


def queue_order(rows):
    early=[rows[j] for j in FIRST]
    groups=defaultdict(deque)
    for i,r in enumerate(rows):
        if i not in FIRST:groups[r["scene"]].append(r)
    order=list(early)
    while any(groups.values()):
        for scene in sorted(groups):
            if groups[scene]:order.append(groups[scene].popleft())
    return order


def runner_fingerprint():
    commit=subprocess.check_output(["git","-C",str(RUNNER.parent),"rev-parse","HEAD"],text=True).strip()
    if commit!=RUNNER_COMMIT:raise ValueError("Unexpected canonical worker")
    root=ROOT/"experiments/aa_wave1_20261203_01";hist=root/"arms/ep83_A0/historical_runtime.json"
    policy=DEPLOY/"vlfm/policy/base_objectnav_policy.py"
    if file_hash(policy)!=POLICY_SHA:raise ValueError("Frozen policy changed")
    files=[RUNNER,RUNNER.with_name("paired_trace.py"),RUNNER.with_name("voxel_memory.py"),Path(__file__).with_name("diagnostic_output.py"),Path(__file__).with_name("recoverable_native.py")]
    return dict(runner_commit=commit,runtime_sha256=file_hash(hist),source_manifest_sha256=file_hash(root/"source_manifest.json"),
                policy_sha256=POLICY_SHA,adapter_sha256=file_hash(Path(__file__).with_name("diagnostic_output.py")),implementation={str(f):file_hash(f) for f in files})


def proof_references():
    root=LIVE/"canonical_reference01";f=root/"plan.json";selection=read(f)
    if selection["cohort_sha256"]!=COHORT_SHA or selection["code"]!=RUNNER_COMMIT:raise ValueError("Reference cohort/worker changed")
    records=[]
    for q in selection["selection_rows"]:
        location=root/("row_%04d"%q["offset"])
        candidates=list(location.glob("*/attempt_*/outcome.json"))
        if not candidates:
            records.append(dict(offset=q["offset"],uid=q["uid"],strict_reuse=False,reason="No finished full baseline when inspected"));continue
        folder=candidates[-1].parent
        wave=read(location/"wave.json");launch=read(folder/"launch.json");o=read(folder/"outcome.json")
        records.append(dict(offset=q["offset"],uid=q["uid"],source=str(folder),steps=o["steps"],
                   services=wave["service_identity"],canonical=wave["paired_request_seeds"] and wave["slabbed_lookup"] and
                   wave["default_native_step_limit"]==500 and launch["commit"]==RUNNER_COMMIT and launch["arm"]=="baseline",
                   strict_reuse=False,reason="Full native-output recording; production protocol requires compact-output seal and identical canonical paired requests",
                   action_sha=o["action_sha256"],prefix_sha=file_hash(folder/"prefix.jsonl"),draws_sha=file_hash(folder/"draws.jsonl")))
    return records


def register(out):
    if file_hash(COHORT)!=COHORT_SHA:raise ValueError("Historical row registry changed")
    rows=[json.loads(l) for l in COHORT.read_bytes().splitlines()]
    if len(rows)!=2000 or len({r["uid"] for r in rows})!=2000 or len({r["scene"] for r in rows})!=20:raise ValueError("Invalid original cohort")
    if [r["historical_global_index"] for r in rows]!=list(range(2000)):raise ValueError("Historical order mismatch")
    fp=runner_fingerprint()
    service_sha=immutable_hash(SERVICES)
    groups=defaultdict(list)
    for r in rows:groups[r["scene"]].append(r)
    mapped={};inventory={}
    for scene,group in groups.items():
        path=Path(group[0]["source"])
        if not path.is_file():raise FileNotFoundError(path)
        sh=file_hash(path); inventory[scene]=dict(source=str(path),sha=sh,rows=len(group))
        with gzip.open(path,"rt") as f:data=json.load(f)
        for r in group:
            if r["cohort"]!="historical_discovery" or "hm3d/val/" not in r["scene_path"] or r["source_sha256"]!=sh:raise ValueError("Source origin differs")
            episode=data["episodes"][r["row_index"]]
            hash_raw=hashlib.sha256(json.dumps(episode,sort_keys=True).encode()).hexdigest()
            if hash_raw!=r["row_sha256"] or str(episode["episode_id"])!=r["raw_episode_id"] or episode["object_category"]!=r["category"]:
                raise ValueError("Wrong actual episode identity")
            if episode["start_position"]!=r["start_position"] or episode["start_rotation"]!=r["start_rotation"]:raise ValueError("Start pose mismatch")
            mapped[r["uid"]]=dict(source=str(path),scene=scene,row_index=r["row_index"],raw_episode_id=episode["episode_id"],
                 category=r["category"],split="val",row_sha256=hash_raw,shard_sha256=sh,canonical_episode_sha256=canonical_hash(episode),
                 arm="baseline",step_budget=500,seed=100,service_revision_sha256=service_sha,render_gpu=2,voxel_memory_mode="bounded",
                 output_mode="compact",paired_trace=True,initial_fork=None,policy_gpu=3,
                 **{k:v for k,v in fp.items() if k!="implementation"})
    specs=out/"specs";specs.mkdir(exist_ok=True);queue=[]
    for r in queue_order(rows):
        i=r["historical_global_index"];spec=mapped[r["uid"]];p=specs/(f"{i:04d}.json")
        if p.is_file():
            if read(p)!=spec:raise ValueError("Refusing to replace an existing source specification")
        else:atomic_json(p,spec)
        queue.append(dict(index=i,uid=r["uid"],scene=r["scene"],historical_uid=r["historical_uid"],
                          historical_policy=r["historical_provenance"]["policy_sha256"],spec_sha=canonical_hash(spec)))
    plan=dict(schema=1,registered_utc=timestamp(),cohort_sha=COHORT_SHA,fold="historical discovery only, HM3Dv1 val",
          count=len(queue),settings=dict(policy_gpu=3,renderer_gpu=2,seed=100,budget=500,paired_trace=True,compact=True,voxel="bounded",
          fair_release_seconds=10,lock=str(LOCK)),signature=fp,services=[str(p) for p in SERVICES],immutable_services=service_sha,
          scene_inventory=inventory,order="First canonical reference offsets 0,9,34, then deterministic round-robin over sorted physical scene IDs and original within-scene order",
          queue=queue,queue_sha=canonical_hash(queue),reference_audit=proof_references(),first_gate=str(out/"canonical_gate/comparison.json"),
          environment_receipt=str(LIVE/"runtime_identity02.json"),environment_sha=file_hash(LIVE/"runtime_identity02.json"),
          free_disk_bytes=shutil.disk_usage(out).free)
    if (out/"registry.json").is_file():raise ValueError("Registry already sealed; use existing schedule")
    atomic_json(out/"registry.json",plan)
    return plan


def assert_gate(out):
    f=out/"canonical_gate/comparison.json"
    if not f.is_file():return False
    x=read(f)
    if not x.get("passed") or not all(x.get("checks",{}).values()) or not x.get("prior32_checks") or not all(x["prior32_checks"].values()):
        raise ValueError("Canonical output or prior compact32 gate failed")
    gp=out/"canonical_gate/plan.json"
    if file_hash(gp)!=x["plan_sha"] or read(gp)["runner_sha"]!=file_hash(RUNNER) or x["requests"]<1:raise ValueError("Canonical evidence incomplete")
    for tag in ("native","compact"):
        folder=Path(x[tag])
        if any(file_hash(folder/k)!=digest for k,digest in x["source_"+tag].items()):raise ValueError("Canonical integration gate evidence changed")
    return True


def seal_trial(slot,spec):
    receipt=read(slot/"completed.json");folder=slot/receipt["attempt"]
    if receipt["spec_sha256"]!=canonical_hash(spec) or receipt["observed_runtime"]!=observed(spec) or verify_frozen(folder,spec)!=receipt["files"]:
        raise ValueError("Invalid attempt seal")
    if (folder/"failed_requests.jsonl").is_file():raise ValueError("Failed seeded model request")
    result=read(folder/"outcome.json");identity=read(folder/"identity.json")
    prefix=[json.loads(l) for l in (folder/"prefix.jsonl").read_bytes().splitlines()]
    responses=[json.loads(l) for l in (folder/"draws.jsonl").read_bytes().splitlines()]
    if len(prefix)!=result["steps"] or [r["t"] for r in prefix]!=list(range(len(prefix))) or [r["action"] for r in prefix]!=result["actions"]:
        raise ValueError("Sensor prefix vs original actions disagree")
    if any(set(r["pre"])!={"depth","rgb","gps","compass"} for r in prefix):raise ValueError("Incomplete canonical observation fingerprints")
    seen=Counter()
    for row in responses:
        request=row["request"];i=seen[request];seen[request]+=1
        seed=int.from_bytes(hashlib.sha256(f"{identity['episode_sha256']}/100/{request}/{i}".encode()).digest()[:4],"big")>>1
        if row["occurrence"]!=i or row["seed"]!=seed:raise ValueError("Paired Qwen seed differs")
    relative={n:file_hash(folder/n) for n in ("prefix.jsonl","draws.jsonl","selected_live.json","output_counters.json","service_generation.json")}
    counters=read(folder/"output_counters.json")
    if counters["mode"]!="compact" or counters["collage_writes_suppressed"]<0:raise ValueError("Compact output not active")
    payload=dict(spec_sha=canonical_hash(spec),attempt=receipt["attempt"],additional_files=relative,steps=result["steps"],draws=len(responses),
                 native_metrics=result["metrics"]["metrics"],action_sha=result["action_sha256"],action_mode_sha=result["action_mode_sha256"])
    proof=slot/"canonical_completed.json"
    if proof.is_file():
        if read(proof)!=payload:raise ValueError("Previously certified canonical result changed")
    else:atomic_json(proof,payload)
    return payload


def scheduler(out,limit):
    plan=read(out/"registry.json");queue=plan["queue"]
    if canonical_hash(queue)!=plan["queue_sha"] or runner_fingerprint()!=plan["signature"]:raise ValueError("Queue or pinned source implementation changed")
    if immutable_hash(SERVICES)!=plan["immutable_services"]:raise ValueError("Frozen production services changed")
    registry_hash=file_hash(out/"registry.json")
    with (out/"supervisor.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        append(out/"supervisor.jsonl",dict(event="start",registry_sha=registry_hash))
        while not assert_gate(out):time.sleep(20)
        done=set();failures=Counter();waiting=deque(queue)
        for q in queue:
            slot=out/"slots"/f"{q['index']:04d}"
            if (slot/"completed.json").is_file():
                spec=read(out/"specs"/(f"{q['index']:04d}.json"));seal_trial(slot,spec);done.add(q["index"])
        if done:append(out/"supervisor.jsonl",dict(event="verified_existing",count=len(done)))
        while waiting:
            if (out/"pause.request").is_file():append(out/"supervisor.jsonl",dict(event="operator_pause"));return
            q=waiting.popleft();i=q["index"]
            if i in done:continue
            if limit and len(done)>=limit:break
            specpath=out/"specs"/f"{i:04d}.json";spec=read(specpath)
            if canonical_hash(spec)!=q["spec_sha"]:raise ValueError("One frozen specification changed")
            try:
                [resolve_service(p) for p in SERVICES]
                with socket.create_connection(("127.0.0.1",14181),timeout=5):pass
                if shutil.disk_usage(out).free<12*2**30:raise OSError("Less than 12 GiB free")
            except (RuntimeError,OSError) as e:
                append(out/"supervisor.jsonl",dict(event="resource_wait",message=str(e),index=i));waiting.appendleft(q);time.sleep(60);continue
            slot=out/"slots"/f"{i:04d}";logs=out/"dispatch_logs";logs.mkdir(exist_ok=True)
            cmd=[sys.executable,"-u",str(Path(__file__).with_name("recoverable_native.py")),str(RUNNER),str(specpath),str(slot),str(LOCK),"--gpu","3","--services",*map(str,SERVICES)]
            env=dict(os.environ,CH4_PAIRED_TRACE="1",CH4_RENDER_PHYSICAL_GPU="2",CH4_NATIVE_VOXEL_MEMORY="0",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
            env.pop("CH4_INITIAL_FORK",None)
            log=logs/(f"{i:04d}_{time.time_ns()}.log")
            append(out/"supervisor.jsonl",dict(event="queued_gpu",index=i,uid=q["uid"],log=str(log)))
            with log.open("xb") as f:status=subprocess.run(cmd,stdout=f,stderr=f,env=env).returncode
            if status!=0:
                failures[i]+=1;detail=log.read_text(errors="replace")[-900:]
                append(out/"supervisor.jsonl",dict(event="failed_preserved",index=i,returncode=status,detail=detail,attempts_this_invocation=failures[i]))
                if failures[i]<3:waiting.append(q)
            else:
                res=seal_trial(slot,spec);done.add(i)
                append(out/"supervisor.jsonl",dict(event="canonical_completed",index=i,count=len(done),steps=res["steps"],draws=res["draws"]))
            # Other processes awaiting the same native flock have a full interval to obtain it.
            time.sleep(plan["settings"]["fair_release_seconds"])
        state=dict(registry_sha=registry_hash,finished=len(done),missing=[q["index"] for q in queue if q["index"] not in done])
        atomic_json(out/"checkpoint.json",state)
        if len(done)==len(queue):atomic_json(out/"complete.json",state)
        append(out/"supervisor.jsonl",dict(event="queue_exhausted",finished=len(done),pending=len(state["missing"])))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("operation",choices=("register","run"))
    p.add_argument("out",type=Path);p.add_argument("--limit",type=int,default=0);a=p.parse_args()
    if a.operation=="register":register(a.out)
    else:scheduler(a.out,a.limit)
