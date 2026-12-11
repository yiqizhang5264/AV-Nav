"""Exercise restart after interruption against a copied real Habitat worker outcome, CPU only."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import yaml

from resume_episode import EVIDENCE,canonical_hash,file_hash,observed,reserve_run


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source_arm",type=Path);p.add_argument("suite",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    src=a.source_arm
    def read(p):return json.loads(p.read_bytes())
    original=read(src/"identity.json");launch=read(src/"launch.json")
    row=next(x for x in read(src.parent/"plan.json")["rows"] if x["row_index"]==original["row_index"] and x["scene"]==original["scene"])
    seed=yaml.safe_load((src/"hydra/.hydra/config.yaml").read_text())["habitat"]["seed"]
    service=canonical_hash([file_hash(a.suite/"qwen04/plan.json"),file_hash(a.suite/"vision03/plan.json")])
    spec=dict(scene=original["scene"],row_index=row["row_index"],raw_episode_id=original["raw_episode_id"],
              category=original["category"],split=original["split"],row_sha256=row["row_sha256"],
              shard_sha256=original["shard_sha256"],canonical_episode_sha256=original["episode_sha256"],
              arm=launch["arm"],step_budget=launch["step_budget"],seed=seed,runner_commit=launch["commit"],
              policy_sha256=launch["policy_sha256"],runtime_sha256=launch["runtime"],source_manifest_sha256=launch["source_manifest"],
              service_revision_sha256=service,output_mode="native",adapter_sha256=hashlib.sha256(b"native-output").hexdigest())
    slot=a.out/"slot"
    def interrupted(path,spec):
        path.mkdir();shutil.copyfile(src/"identity.json",path/"identity.json")
        raise InterruptedError("injected before terminal metrics")
    def replay(path,spec):
        path.mkdir()
        for name in EVIDENCE:shutil.copyfile(src/name,path/name)
        return observed(spec)
    try:reserve_run(slot,spec,interrupted)
    except InterruptedError:pass
    else:raise RuntimeError("expected interruption")
    state,completed=reserve_run(slot,spec,replay)
    assert state=="ran" and completed.name=="attempt_0002"
    def forbidden(path,spec):raise RuntimeError("tried to relaunch a validated slot")
    assert reserve_run(slot,spec,forbidden)==("reused",completed)
    checks=["partial_attempt_retained","retry_gets_new_attempt","complete_skip_without_worker"]
    try:reserve_run(slot,dict(spec,seed=seed+1),forbidden)
    except ValueError:checks.append("reject_changed_seed")
    else:raise RuntimeError("accepted changed seed")
    receipt=read(slot/"completed.json")
    # The corruption is injected only into a separate, test-owned copy.
    bad=a.out/"corrupt_slot";shutil.copytree(slot,bad)
    with (bad/completed.name/"worker.log").open("ab") as f:f.write(b"\ncorruption fixture\n")
    try:reserve_run(bad,spec,forbidden)
    except ValueError:checks.append("reject_modified_completed_log")
    else:raise RuntimeError("accepted modified transcript")
    report=dict(source=str(src),configured_seed=seed,completed=completed.name,receipt=receipt,checks=checks)
    (a.out/"report.json").write_text(json.dumps(report,indent=2))
    print(checks)


if __name__=="__main__":main()
