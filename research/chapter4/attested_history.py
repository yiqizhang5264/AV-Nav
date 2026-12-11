"""Register three mechanism contrasts against the actual full historical native slots."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

CASES = {1184:("XB4GS9ShBRE",75,"sofa"),1524:("mv2HUxq3B53",19,"bed"),
         229:("zt1RVoi7PcG",31,"tv_monitor")}


def run(canon,root,execute):
    sys.path.insert(0,str(canon))
    from canonical_baseline_queue import BASE, LIVE, LOCK, RUNNER, SERVICES
    from canonical_pair_report import record
    from frozen_candidate import sha,verify
    from frozen_pair_protocol import immutable,extra_receipt
    baseline=BASE/"ch4_native_2000_20261212_a"
    reg=json.loads((baseline/"registry.json").read_bytes())
    train=BASE/"ch4_attested_native_20261212_a"
    work=Path(__file__).resolve().parents[2]
    code=subprocess.check_output(["git","-C",str(work),"rev-parse","HEAD"],text=True).strip()
    root.mkdir(parents=True,exist_ok=True)
    candidate=root/"candidate"
    def ref(name):
        return dict(relative_path=name,sha256=sha(work/name))
    evidence=train/"protocol.json"
    artifact=dict(schema="ch4-online-adapter-v1",status="frozen",method_id="first_write_verified_surface",
        git_commit=code,worktree=str(work),entrypoint=ref("research/chapter4/attested_entry.py"),
        config=ref("research/chapter4/attested_config.json"),models={},
        canonical_runner_commit="52dd9ab7574fceead2595aa9de979be52eae987a",
        shared_services_sha256=reg["immutable_services"],native_environment_sha256=reg["environment_sha"],
        development_evidence=[dict(role="fit",path=str(evidence),sha256=sha(evidence))],
        used_privileged_online_inputs=False)
    manifest=root/"artifact.json"
    immutable(manifest,artifact);digest=sha(manifest);verify(manifest,digest)
    immutable(root/"protocol.json",dict(artifact=digest,training_path=str(train),
        preregistration="two legal-to-disjoint rejections, one legal monitor newly rejected; purposive historical attribution only",
        offsets=list(CASES),baseline_slots=str(baseline/"slots"),native_baseline_registry_sha=sha(baseline/"registry.json"),
        registered_controller_sha256=json.loads((work/"research/chapter4/attested_config.json").read_bytes())["controller_sha256"],
        native_actions_only=True,wait_for_complete_training=True,role="historical_discovery"))
    (candidate/"specs").mkdir(parents=True,exist_ok=True)
    for i,identity in CASES.items():
        p=baseline/"specs"/f"{i:04d}.json"
        spec=json.loads(p.read_bytes())
        if (spec["scene"],spec["row_index"],spec["category"])!=identity:
            raise ValueError("Historical goal spec mismatch: "+str((i,identity,spec["category"])))
        spec.update(arm="frozen_candidate",candidate_artifact=str(manifest),
                    candidate_artifact_sha256=digest,native_environment_sha256=reg["environment_sha"])
        immutable(candidate/"specs"/p.name,spec)
    if not execute:
        return
    while not (train/"complete.json").is_file():
        time.sleep(45)
    for i in CASES:
        n=f"{i:04d}";slot=candidate/"slots"/n
        spec=candidate/"specs"/(n+".json")
        # The paired native baseline is the common real production artifact.
        while not (baseline/"slots"/n/"canonical_completed.json").is_file():
            time.sleep(45)
        extra_receipt(baseline,i,None)
        cmd=[sys.executable,"-u",str(canon/"recoverable_native.py"),str(RUNNER),str(spec),str(slot),
             str(LOCK),"--gpu","3","--services",*map(str,SERVICES)]
        subprocess.run(cmd,check=True)
        extra_receipt(candidate,i,digest)
        a,b=record(baseline,i),record(candidate,i)
        immutable(root/("pair_"+n+".json"),dict(baseline=a,candidate=b))
    immutable(root/"complete.json",dict(mechanism_contrasts=3,registry_sha=sha(root/"protocol.json")))
    

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("canonical_tools",type=Path)
    p.add_argument("output",type=Path);p.add_argument("--execute",action="store_true")
    a=p.parse_args();run(a.canonical_tools,a.output,a.execute)
