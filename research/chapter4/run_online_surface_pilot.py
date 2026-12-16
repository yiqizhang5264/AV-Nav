"""Run a frozen small natural-terminal BeliefMapNav pilot on the per-episode GPU queue."""
import argparse
import collections
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

from cohort_wave import check_row, locked_plan, read_rows
from continue_fit import lease
from paired_audit import compare
from services import free
from source_pair import digest, run_arm, save


ACTIVE = "memory_pilot_latest"
CONTROL = "memory_pilot_shadow"
HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def replace_json(path, value):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    os.replace(tmp, path)


def identities(qwen, vision):
    q = read(qwen / "plan.json")["ports"]["qwen"]
    v = read(vision / "plan.json")["ports"]
    return dict(qwen_snapshot=Path(q["model"]).resolve().name, qwen_launch_sha=q["launch_source"],
                vision={k: [s["module_sha"], s["weight_sha"]] for k, s in sorted(v.items())})


def metrics(dest, row, arm, elapsed):
    prefix = read_rows(dest / "prefix.jsonl")
    printed = read(dest / "outcome.json")
    decisions = read_rows(dest / "ch4_surface_memory.jsonl")
    commands = [q for q in decisions if q["event"] == "decision"]
    actual = [q["action"] for q in prefix]
    if [q["t"] for q in prefix] != list(range(len(actual))) or not actual:
        raise ValueError("Incomplete returned-action trace")
    if len(actual) > 500 or (len(actual) < 500 and actual[-1] != 0):
        raise ValueError("Episode did not run to native STOP or the 500-action limit")
    if printed["truncated_protocol"] or len(printed["actions"]) != len(actual):
        raise ValueError("Truncated or incomplete console trace")
    by_step = {q["t"]: q for q in commands}
    if len(commands) != len(by_step):
        raise ValueError("Duplicate intervention observations in one step")
    for t, q in by_step.items():
        if not 0 <= t < len(actual) or q["executed"] != actual[t]:
            raise ValueError("Candidate command differs from Habitat-bound action")
    for t, (p, a) in enumerate(zip(printed["actions"], actual)):
        if p != a and (t not in by_step or by_step[t]["native"] != p):
            raise ValueError("Unexplained difference between native console and returned action")
    changed = [q for q in commands if q["executed"] != q["native"]]
    if arm == CONTROL and changed:
        raise ValueError("Shadow changed the navigation policy")
    m = printed["metrics"]["metrics"]
    length = m.get("traveled_distance", m.get("path_length"))
    coords = [q.get("gps") for q in prefix]
    if coords and all(v is not None and len(v) == 3 for v in coords) and actual[-1] != 1:
        if length is None:
            length = sum(math.dist(a, b) for a, b in zip(coords, coords[1:]))
    return dict(uid=row["uid"], row_sha256=row["row_sha256"], seed=100, arm=arm, status="complete",
                success=int(m["success"]), spl=m["spl"], action_count=len(actual), review_calls=len(read_rows(dest / "draws.jsonl")),
                path_length_m=length, runtime_s=elapsed, record=str(dest), prefix_sha=digest(dest / "prefix.jsonl"),
                trace_sha=digest(dest / "ch4_surface_memory.jsonl"),
                decisions=len(commands), triggers=sum(bool(q.get("triggered")) for q in commands),
                extra_sam_calls=sum(int(q.get("extra_sam",0)) for q in decisions if q["event"]=="surface"),
                changed_actions=len(changed), first_changed_step=changed[0]["t"] if changed else None,
                native_console_differences=sum(a != b for a, b in zip(printed["actions"], actual)),
                events=dict(collections.Counter(q["event"] for q in decisions)))


def run_natural(a, row, arm, split, *, colocate=False):
    folder = a.out / f"{row['offset']:03d}" / arm
    folder.mkdir(parents=True, exist_ok=True)
    good = list(folder.glob("attempt_*/record.json"))
    if len(good) > 1:
        raise ValueError("Duplicate completed arm")
    if good:
        return good[0]
    gpu = getattr(a, "policy_gpu", 3)
    if free(gpu) < (17000 if colocate else 14000) or (not colocate and free(2) < 1024):
        return None
    q = lease(a.services, a.out, HERE / "services.py", "qwen", a.services / "qwen04")
    v = lease(a.services, a.out, HERE / "services.py", "vision", a.services / "vision03")
    if not q or not v:
        return None
    if shutil.disk_usage(a.out).free < 8 * 1024**3:
        raise OSError("Less than 8 GiB remain for native evaluation artifacts")
    service = identities(q, v)
    locked_plan(a.out / "service_identity.json", service)
    os.environ.update(read(q / "ready.json")["env"], CH4_PAIRED_TRACE="1",
                      CH4_PILOT_QWEN_CACHE=str((folder.parent/"qwen_common").resolve()),
                      OPENAI_API_KEY="local", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if colocate:
        os.environ.pop("CH4_RENDER_PHYSICAL_GPU", None)
    else:
        os.environ["CH4_RENDER_PHYSICAL_GPU"] = "2"
    for name in ("CH4_NATIVE_VOXEL_MEMORY", "CH4_INITIAL_FORK"):
        os.environ.pop(name, None)
    dest = folder / f"attempt_{time.time_ns()}"
    start = time.monotonic()
    print("RUN", row["uid"], arm, str(dest), flush=True)
    try:
        run_arm(dest, row["scene"], row["row_index"], split, arm, 500, gpu)
        result = metrics(dest, row, arm, time.monotonic() - start)
    except Exception as exc:
        if dest.exists():
            save(dest / "failed_run.json", dict(error=repr(exc), elapsed_s=time.monotonic()-start))
        if any((d / "released.json").exists() for d in (q, v)):
            return None
        if colocate and (dest / "worker.log").exists():
            tail = (dest / "worker.log").read_text(errors="replace")[-8192:].lower()
            if any(k in tail for k in ("cuda out of memory", "cuda_error_out_of_memory",
                                       "cuda error: out of memory", "cudaerrormemoryallocation",
                                       "connection refused", "connection reset by peer")):
                save(dest / "resource_interruption.json", dict(reason="resource or connection", time=time.time()))
                if len(list(folder.glob("attempt_*/resource_interruption.json"))) <= 2:
                    print("RETRY_RESOURCE", row["uid"], arm, dest, flush=True)
                    return None
        raise
    save(dest / "pilot_services.json", dict(identity=service, qwen=str(q), vision=str(v)))
    save(dest / "record.json", result)
    print("RESULT", row["uid"], arm, result["success"], result["action_count"], flush=True)
    return dest / "record.json"


def report_pair(control_path, test_path):
    c, t = (read(f) for f in (control_path, test_path))
    base, variant = control_path.parent, test_path.parent
    if (c["uid"],c["row_sha256"],c["seed"]) != (t["uid"],t["row_sha256"],t["seed"]):
        raise ValueError("Episode, row hash or seed differs")
    if (c["arm"], t["arm"]) != (CONTROL, ACTIVE):
        raise ValueError("Expected the registered fresh passive and active arms")
    for name in ("identity.json", "selected_live.json"):
        if read(base/name) != read(variant/name):
            raise ValueError("Start or goals differ: " + name)
    left,right=(read(d/"launch.json") for d in (base,variant))
    for key in ("step_budget","gpu","render_gpu","runtime","policy_sha256","source_manifest","ports"):
        if left[key] != right[key]:
            raise ValueError("Runtime mismatch: " + key)
    if read(base/"pilot_services.json")["identity"] != read(variant/"pilot_services.json")["identity"]:
        raise ValueError("Unable to match service snapshots and weight fingerprints")
    for p in (base,variant):
        if not (p/"voxel_equivalence.jsonl").is_file():
            raise ValueError("Missing bounded-memory native computation record")
        if not all(e["exact_equal"] for e in read_rows(p/"voxel_equivalence.jsonl")):
            raise ValueError("Native voxel equality check failed")
        if len(list((p/"merge_images").glob("*/*.jpg"))) != read(p/"outcome.json")["steps"]:
            raise ValueError("Reference did not use complete native frame output")
    for name in ("hydra_overrides.json","hydra/.hydra/config.yaml"):
        if (base/name).read_text().replace(str(base),"{attempt}") != (variant/name).read_text().replace(str(variant),"{attempt}"):
            raise ValueError("Effective Habitat configuration differs: " + name)
    pre=compare(read_rows(base/"prefix.jsonl"),read_rows(variant/"prefix.jsonl"),
                read_rows(base/"draws.jsonl"),read_rows(variant/"draws.jsonl"))
    first=t["first_changed_step"]
    if not pre["predecision_inputs_equal"] or pre["first_changed_action"]!=first or (first is None and not pre["all_actions_equal"]):
        raise ValueError("Mismatch before first actual intervention: " + json.dumps(pre))
    if first is not None:
        control_events=read_rows(base/"ch4_surface_memory.jsonl")
        active_events=read_rows(variant/"ch4_surface_memory.jsonl")
        def decision_at(events):
            return next((e for e in events if e["event"]=="decision" and e["t"]==first),None)
        a,b=decision_at(control_events),decision_at(active_events)
        if not a or not b or (a["native"],a["proposed"])!=(b["native"],b["proposed"]):
            raise ValueError("Pre-intervention native action or observation proposal differed")
        if pre["diverging_actions"] != [a["native"], b["proposed"]]:
            raise ValueError("First divergence was not caused by executing the stored proposal")
    if first is None and (c["success"]!=t["success"] or not math.isclose(c["spl"],t["spl"],abs_tol=1e-7)):
        raise ValueError("Matched complete actions gave different terminal outcomes")
    def delta(k):
        return t[k]-c[k] if c.get(k) is not None and t.get(k) is not None else None
    return dict(uid=t["uid"],status="bound",control=str(control_path),candidate=str(test_path),archived_reference=False,
                control_sha=digest(control_path),candidate_sha=digest(test_path),prefix=pre,
                original_success=c["success"],candidate_success=t["success"],recovered=int(not c["success"] and t["success"]),
                regressed=int(c["success"] and not t["success"]),delta_spl=delta("spl"),delta_actions=delta("action_count"),
                delta_reviews=delta("review_calls"),delta_path_m=delta("path_length_m"),delta_runtime_s=delta("runtime_s"),
                delta_extra_sam_calls=delta("extra_sam_calls"),
                triggers=t["triggers"],changed_actions=t["changed_actions"],first_changed_step=first)


def run(a):
    a.out.mkdir(parents=True, exist_ok=True)
    lock=(a.out/"run.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    dev = getattr(a, "development_cohorts", None) is not None
    gpu = getattr(a, "policy_gpu", 3)
    if gpu != 3 and not (dev and gpu == 2 and (a.out / "transfer.json").is_file()):
        raise ValueError("Device change requires a registered development transfer")
    if dev:
        from p02_development import plan
        if a.registry.resolve() != (a.out / "registration.json").resolve():
            raise ValueError("Development registration must be local to its own run")
        locked_plan(a.registry, plan(a.development_cohorts))
    spec=read(a.registry)
    rows=spec["rows"]
    if not dev and ([q["offset"] for q in rows] != [0,4,8,12] or len({q["scene"] for q in rows}) != 4):
        raise ValueError("Expected four frozen fit-scene rows")
    sha=subprocess.check_output(["git","-C",str(HERE),"rev-parse","HEAD"],text=True).strip()
    protocol=dict(registry=str(a.registry),registry_sha=digest(a.registry),commit=sha,
        policy_sha=digest(HERE/"online_surface_pilot.py"),arm=ACTIVE,reference=CONTROL,
        arm_sequence="Even pair positions: latest then passive; odd: passive then latest. Both freshly run.",
        request_coupling="Share Qwen answer only for identical episode, request, occurrence and seed; preserve source and timings.",
        scheduling=f"Shared policy GPU{gpu} lease held for at most the two arms of one row; release between rows.",
        cap=500,seed=100,fit_offsets=[0,4,8,12],endpoints=["recovered","regressed","delta_spl","delta_actions","delta_reviews","delta_path_m","delta_runtime_s"],
        scope="Feasibility signal on four fit scenes, including zero-trigger rows. No formal heldout or population-effect estimate.")
    if dev:
        del protocol["fit_offsets"]
        protocol.update(development_offsets=spec["offsets"], scope=spec["scope"], policy_gpu=gpu, render_gpu=gpu,
                        minimum_free_mib=17000, request_coupling="Per-episode exact seeded Qwen payload cache.",
                        retry="Keep partial attempts. Retry lease expiry and at most two other GPU or transport failures per arm.")
    if gpu == 2:
        protocol.update(transfer_sha=digest(a.out / "transfer.json"), inherited_gpu3_offsets=[0,1],
                        gpu2_offsets=list(range(2,16)), colocated_qwen=True, min_service_ttl_s=2100,
                        latency="Stratify timing by device and exclude cache hits from fresh Qwen latency.")
    locked_plan(a.out/"protocol.json",protocol)
    completed=[]
    for index,row in enumerate(rows):
        split=check_row(row)
        if split!="train":
            raise ValueError("This pilot requires rows from the training split")
        folder=a.out/f"{row['offset']:03d}"
        pair_path=folder/"comparison.json"
        if not pair_path.exists():
            arms = (ACTIVE,CONTROL) if index%2==0 else (CONTROL,ACTIVE)
            artifacts = {}
            while len(artifacts) < len(arms):
                print("QUEUE_PAIR", row["uid"], flush=True)
                with (a.services / f".ch4_policy_gpu{gpu}.lock").open("a") as slot:
                    fcntl.flock(slot,fcntl.LOCK_EX)
                    for arm in arms:
                        if arm not in artifacts:
                            record = run_natural(a,row,arm,split,colocate=dev)
                            if record is None:
                                break
                            artifacts[arm] = record
                if len(artifacts) < len(arms):
                    time.sleep(15)
            try:
                paired = report_pair(artifacts[CONTROL],artifacts[ACTIVE])
            except ValueError as error:
                paired = dict(uid=row["uid"],status="unbound",reason=str(error),
                              control=str(artifacts[CONTROL]),candidate=str(artifacts[ACTIVE]))
            save(pair_path,paired)
        completed.append(read(pair_path))
        valid=[r for r in completed if r["status"]=="bound"]
        replace_json(a.out/"progress.json",dict(completed=len(completed), bound=len(valid),registered=len(rows),pairs=completed,
              recovered=sum(r["recovered"] for r in valid),regressed=sum(r["regressed"] for r in valid),
              mean_delta_spl=sum(r["delta_spl"] for r in valid)/len(valid) if valid else None))
        print("PAIRED",row["uid"],json.dumps(completed[-1]),flush=True)
    locked_plan(a.out/"complete.json",dict(pairs=len(completed),progress_sha=digest(a.out/"progress.json")))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-cohorts", type=Path,
                        help="Use the SHA-locked development block and co-locate policy and renderer on GPU3.")
    for name in ("registry","services","out"):
        parser.add_argument(name,type=Path)
    run(parser.parse_args())
