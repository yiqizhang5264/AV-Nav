"""Pair a frozen episode selection across experiment arms without selecting by outcome."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

from source_pair import run_arm, save, digest, read_gzip


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("services",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--fold",choices=("fit","development"),required=True)
    p.add_argument("--offset",type=int,default=0)
    p.add_argument("--count",type=int,default=1)
    p.add_argument("--arms",nargs="+",choices=("baseline","passive","sham","shared","evidence","direct","active","fixed"),
                   default=("baseline","passive"))
    p.add_argument("--cap",type=int,default=500)
    p.add_argument("--gpu",type=int,required=True)
    p.add_argument("--vision-lease",type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    if not 1<=a.cap<=500 or a.count<1 or a.offset<0:
        raise ValueError("Invalid experimental limits")
    rows=[r for r in json.loads(a.manifest.read_text())["pilot"] if r["fold"]==a.fold]
    rows=rows[a.offset:a.offset+a.count]
    if len(rows)!=a.count:
        raise ValueError("Insufficient registered episodes")
    save(a.out/"plan.json",dict(fold=a.fold,rows=rows,manifest_sha256=digest(a.manifest),
         arms=a.arms,step_cap=a.cap,resources=str(a.services),gpu=a.gpu))
    # Avoid accidental overlap between queues using the same policy allocation.
    lock=(a.services.parent/f".ch4_policy_gpu{a.gpu}.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX)
    pairs=[]
    try:
        until=time.monotonic()+650
        leases=[a.services]+([a.vision_lease] if a.vision_lease else [])
        while not all((d/"ready.json").exists() for d in leases):
            if any((d/"error.json").exists() for d in leases) or time.monotonic()>until:
                raise RuntimeError("Local service readiness failed")
            time.sleep(3)
        os.environ.update(json.loads((a.services/"ready.json").read_text())["env"])
        os.environ.update(OPENAI_API_KEY="local",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
        for row in rows:
            scene,index=row["scene"],row["row_index"]
            shard=Path(row["source"])
            if digest(shard)!=row["source_sha256"]:
                raise ValueError("Manifest shard differs")
            ep=read_gzip(shard)["episodes"][index]
            if hashlib.sha256(json.dumps(ep,sort_keys=True).encode()).hexdigest()!=row["row_sha256"]:
                raise ValueError("Manifest episode row differs")
            claims={}
            for arm in a.arms:
                if any((d/"released.json").exists() for d in leases) or shutil.disk_usage(a.out).free<4*1024**3:
                    raise RuntimeError("Service lease or disk headroom unavailable")
                dest=a.out/f"{scene}_{index}_{arm}"
                print(f"START {scene}:{index} {arm}",flush=True)
                run_arm(dest,scene,index,"train",arm,a.cap,a.gpu)
                claims[arm]=json.loads((dest/"outcome.json").read_text())
                print(f"DONE {scene}:{index} {arm} steps={claims[arm]['steps']}",flush=True)
            record=dict(scene=scene,index=index,arms=claims)
            if "baseline" in claims and "passive" in claims:
                b,o=claims["baseline"],claims["passive"]
                record.update(identical_actions=b["action_sha256"]==o["action_sha256"],
                              identical_modes=b["action_mode_sha256"]==o["action_mode_sha256"],
                              identical_outcomes=b["metrics"]==o["metrics"])
            pairs.append(record)
            save(a.out/f"{scene}_{index}_pair.json",record)
        save(a.out/"completed.json",dict(pairs=len(pairs),truncated_protocol=a.cap!=500))
    except BaseException as exc:
        save(a.out/"failed.json",dict(reason=repr(exc),completed=len(pairs)))
        raise
    finally:
        lock.close()


if __name__=="__main__":
    main()
