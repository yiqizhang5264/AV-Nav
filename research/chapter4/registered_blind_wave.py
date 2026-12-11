"""Run the registered inference, immutable choice lock, and scoring in this order."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import time

from blind_camera_choices import apply
from source_pair import digest, save
from unseal_view_outcomes import unseal


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("source","archive","release","model","out"):
        p.add_argument(n,type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    mutex=(a.out/"run.lock").open("a")
    fcntl.flock(mutex,fcntl.LOCK_EX|fcntl.LOCK_NB)
    record=dict(model_sha256=digest(a.model), source=str(a.source), archive=str(a.archive),
                release=str(a.release), code=subprocess.check_output(["git","-C",str(Path(__file__).parent),
                "rev-parse","HEAD"],text=True).strip(), primary="verified_and_source_verdict",
                ablation="verified_only", baseline="source strong: stay, weak: one ordinary forward",
                endpoint="same initially matched legal instance; achieved strong box and original verifier acceptance",
                evaluation_population="all 407 newly registered starts in existing 48 training scenes",
                test_scope="prospective to this model; same-scene transport across starting distances")
    reg=a.out/"preregistration.json"
    if not reg.exists():
        save(reg,record)
    elif json.loads(reg.read_text())!=record:
        raise ValueError("Study had another registered design")
    while not all(f.is_file() for f in (a.source/"source_only_views.jsonl",a.release/"identity.json")):
        time.sleep(20)
    choice=a.out/"choices.json"
    if not choice.exists():
        apply(a.source/"source_only_views.jsonl",a.source/"protocol.json",a.model,
              a.release/"stay_verdicts.json",a.release/"identity.json",choice)
    locked=a.out/"choice_lock.json"
    if not locked.exists():
        save(locked,dict(choices_sha256=digest(choice),model_sha256=digest(a.model),
                         unix_ns=time.time_ns(),pre_registration_sha=digest(reg)))
    print("LOCKED",digest(choice),flush=True)
    if not (a.out/"evaluation.json").exists():
        unseal(a.source,a.archive,choice,locked,a.out/"evaluation.json")
    print("EVALUATED",digest(a.out/"evaluation.json"),flush=True)
