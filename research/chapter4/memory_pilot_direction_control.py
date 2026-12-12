"""Post-hoc one-turn direction control at a naturally detected historical surface opportunity."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from cohort_wave import check_row, locked_plan, read_rows
from paired_audit import compare
from run_online_surface_pilot import ACTIVE, CONTROL, HERE, read, run_natural
from source_pair import digest, save


ARM = "memory_pilot_opposite_one"


def seed_cache(pilot, out):
    source = pilot / "000/qwen_common"
    dest = out / "000/qwen_common"
    dest.mkdir(parents=True, exist_ok=True)
    manifest = {p.name: digest(p) for p in sorted(source.glob("*.json"))}
    locked_plan(out / "cache_seed.json", dict(source=str(source), sha256=manifest))
    for filename, expected in manifest.items():
        target = dest / filename
        if not target.exists():
            temp = dest / (filename + ".seed")
            shutil.copyfile(source / filename, temp)
            os.replace(temp, target)
        if digest(target) != expected:
            raise ValueError("Seeded Qwen response differs from original: " + filename)


def decisions(attempt):
    return [e for e in read_rows(attempt / "ch4_surface_memory.jsonl") if e["event"] == "decision"]


def analyze(pilot_row, opposite_file):
    opposite = opposite_file.parent
    new = read(opposite_file)
    choices = decisions(opposite)
    turns = [e for e in choices if e["proposed"] is not None]
    if len(turns) != 1 or not turns[0]["triggered"] or turns[0]["latest"] == 0:
        raise ValueError("Opposite arm did not issue exactly one naturally triggered command")
    turn = turns[0]
    toward = 2 if turn["latest"] > 0 else 3
    if turn["executed"] != (3 if toward == 2 else 2):
        raise ValueError("Command did not oppose the measured bearing")
    result = dict(status="bound", uid=new["uid"], t=turn["t"], latest=turn["latest"], native=turn["native"],
                  toward=toward, opposite=turn["executed"], opposite_equal_to_native=turn["executed"]==turn["native"],
                  record=str(opposite_file), contrasts={})
    for role in ("control", "candidate"):
        path = Path(pilot_row[role])
        ref = path.parent
        old = read(path)
        if digest(path) != pilot_row[role+"_sha"] or (old["uid"], old["seed"], old["row_sha256"]) != (new["uid"],new["seed"],new["row_sha256"]):
            raise ValueError("Reference record or task identity changed")
        for filename in ("identity.json", "selected_live.json"):
            if read(ref/filename) != read(opposite/filename):
                raise ValueError("Different live Habitat task")
        for filename in ("hydra_overrides.json","hydra/.hydra/config.yaml"):
            if (ref/filename).read_text().replace(str(ref),"{run}") != (opposite/filename).read_text().replace(str(opposite),"{run}"):
                raise ValueError("Different effective Habitat configuration")
        launch,other = (read(d/"launch.json") for d in (ref,opposite))
        for key in ("step_budget","gpu","render_gpu","source_manifest","policy_sha256","runtime","ports"):
            if launch[key] != other[key]:
                raise ValueError("Different runtime: " + key)
        if read(ref/"pilot_services.json")["identity"] != read(opposite/"pilot_services.json")["identity"]:
            raise ValueError("Service fingerprints differ")
        triggers = [e for e in decisions(ref) if e["triggered"]]
        if len(triggers) != 1:
            raise ValueError("Reference did not have exactly one natural trigger")
        original = triggers[0]
        for key in ("t","history","latest","spatial","native","native_pointnav","floor","xy","yaw"):
            if original[key] != turn[key]:
                raise ValueError(f"Different pre-intervention evidence or native action: {role}/{key}")
        if original["proposed"] != toward or old["arm"] != (CONTROL if role=="control" else ACTIVE):
            raise ValueError("Original direction or arm has changed")
        prefix = compare(read_rows(ref/"prefix.jsonl"), read_rows(opposite/"prefix.jsonl"),
                         read_rows(ref/"draws.jsonl"), read_rows(opposite/"draws.jsonl"))
        differ = original["executed"] != turn["executed"]
        valid = prefix["first_changed_action"] == turn["t"] if differ else prefix["all_actions_equal"]
        if not valid or not prefix["predecision_inputs_equal"]:
            raise ValueError(f"RGB-D/pose, requests or actions failed to bind: {role} {prefix}")
        if not differ and (new["success"] != old["success"] or abs(new["spl"]-old["spl"]) > 1e-7):
            raise ValueError("Same full trajectory gave different terminal results")
        delta = {k: new[k]-old[k] if new.get(k) is not None and old.get(k) is not None else None
                 for k in ("success","spl","action_count","review_calls","path_length_m","runtime_s","extra_sam_calls")}
        result["contrasts"][role] = dict(original=str(path), reference_sha=digest(path), prefix=prefix,
                                         reference_success=old["success"], opposite_success=new["success"],
                                         reference_spl=old["spl"], opposite_spl=new["spl"], opposite_minus_reference=delta)
    return result


def run(a):
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "direction.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        references = read(a.pilot/"000/comparison.json")
        if references["status"]!="bound" or references["changed_actions"]!=1:
            raise ValueError("Expected the originally reported one-override pair at offset 0")
        reg=a.pilot/"registration.json"
        if digest(reg) != read(a.pilot/"protocol.json")["registry_sha"]:
            raise ValueError("Canonical registration changed")
        row, = [r for r in read(reg)["rows"] if r["offset"]==0]
        split=check_row(row)
        if split != "train" or row["uid"] != references["uid"]:
            raise ValueError("Reference and registered training row differ")
        locked_plan(a.out/"direction_protocol.json", dict(post_hoc=True,registration_sha=digest(reg),
                    canonical_pair_sha=digest(a.pilot/"000/comparison.json"),row_uid=row["uid"],arm=ARM,
                    budget=500,seed=100,code=subprocess.check_output(["git","-C",str(HERE),"rev-parse","HEAD"],text=True).strip(),
                    design="From episode start, use the original online history window and trigger. At the first nonzero latest bearing execute one 30-degree turn away and return permanently to native navigation. No registered time or position supplied to policy. Selected after viewing the first pair; no population inference. After paths diverge, novel model requests and future decisions can differ."))
        seed_cache(a.pilot,a.out)
        locked_plan(a.out/"service_identity.json", read(a.pilot/"service_identity.json"))
        if (a.out/"comparison.json").is_file():
            return
        record=None
        while record is None:
            print("QUEUE_DIRECTION",row["uid"],flush=True)
            with (a.services/".ch4_policy_gpu3.lock").open("a") as slot:
                fcntl.flock(slot,fcntl.LOCK_EX)
                record=run_natural(a,row,ARM,split)
            if record is None:
                time.sleep(15)
        try:
            result=analyze(references,record)
        except ValueError as error:
            result=dict(status="unbound",uid=row["uid"],record=str(record),reason=str(error))
        save(a.out/"comparison.json",result)
        print("DIRECTION_RESULT",json.dumps(result),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("pilot","services","out"):
        parser.add_argument(name,type=Path)
    run(parser.parse_args())
