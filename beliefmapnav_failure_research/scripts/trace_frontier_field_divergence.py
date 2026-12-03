"""Inspect an immutable finite prefix of a paired run, its source and rendered outputs."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import struct


FIELDS = {"gain_dict", "room_categories", "room_coords"}
SOURCE = ("policy/itm_policy.py", "policy/utils/acyclic_enforcer.py", "policy/habitat_policies.py",
          "mapping/openfusion/slam.py", "mapping/openfusion/state.py", "planner/SA_inte.py")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read_through_begin(path, cutoff):
    h = hashlib.sha256()
    out = {}
    with path.open("rb") as f:
        first = f.readline()
        h.update(first)
        uid = json.loads(first)["uid"]
        for t in range(cutoff+1):
            for phase in (("begin",) if t == cutoff else ("begin","finish")):
                line = f.readline()
                row = json.loads(line)
                if (row["t"], row["phase"]) != (t,phase):
                    raise ValueError("Prefix ended, branched early or has an inconsistent clock")
                h.update(line)
                out[t,phase] = row["groups"]
    return uid,h.hexdigest(),out


def observe(path, cutoff):
    h = hashlib.sha256()
    points = {}
    with path.open("rb") as f:
        line = f.readline()
        uid = json.loads(line)["uid"]
        h.update(line)
        for t in range(cutoff):
            line = f.readline()
            row = json.loads(line)
            if row["t"] != t:
                raise ValueError("Discontinuous observer")
            h.update(line)
            points[t] = {k:row[k] for k in ("action","mode","xy")}
            points[t]["pointnav"] = [e for e in row["events"] if e["kind"] == "pointnav"]
    return uid,h.hexdigest(),points


def scalar_candidates(targets, bins):
    # np.hstack([0, float32_values]) promotes to float64 on the deployed path.
    # The recorder's float branch hashes b"f" followed by an IEEE-754 double.
    answers = {}
    for k in sorted(set(bins)):
        if not 1 <= k < 2**23:
            raise ValueError("Use finite positive integer score bins")
        lo,hi = (struct.unpack(">I",struct.pack(">f",v))[0] for v in (k,k+1))
        for bits in range(lo,hi):
            value = struct.unpack(">f",struct.pack(">I",bits))[0]
            h = digest(b"f" + struct.pack(">d",value))
            if h in targets:
                if h in answers:
                    raise ValueError("Nonunique numeric witness")
                answers[h] = dict(value=value,float32_bits=f"{bits:08x}",logged_hash=h)
    return answers


def source_audit(root):
    result = {}
    for name in SOURCE:
        path = root / name
        result[name] = digest(path.read_bytes())
    accesses = []
    for path in sorted(root.rglob("*.py")):
        raw = path.read_bytes()
        if not any(f.encode() in raw for f in FIELDS):
            continue
        tree = ast.parse(raw)
        for func in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)):
            for n in ast.walk(func):
                if isinstance(n,ast.Attribute) and n.attr in FIELDS:
                    accesses.append([str(path.relative_to(root)),func.name,n.lineno,n.attr,type(n.ctx).__name__])
    return result,sorted(accesses)


def run(control, treatment, cutoff, bins):
    arms = {"control":control,"treatment":treatment}
    ledgers,observers,evidence = {},{},{}
    uids,roots = set(),set()
    for arm,path in arms.items():
        uid,prefix_sha,ledgers[arm] = read_through_begin(path/"prefix.jsonl",cutoff)
        obs_uid,obs_sha,observers[arm] = observe(path/"observer.jsonl",cutoff)
        uids.update((uid,obs_uid))
        roots.add(Path(json.loads((path/"launch.json").read_text())["policy_root"]).resolve()/"vlfm")
        evidence[arm] = dict(prefix_byte_segment_sha256=prefix_sha,observer_byte_segment_sha256=obs_sha)
    if len(uids)!=1 or len(roots)!=1:
        raise ValueError("Arm identity or deployed runtime differs")
    root = roots.pop()
    source,accesses = source_audit(root)
    a,b = ledgers["control"],ledgers["treatment"]
    differences = {}
    for (t,phase),left in a.items():
        right = b[t,phase]
        for k in sorted(left.keys()|right.keys()):
            if left.get(k)!=right.get(k):
                differences.setdefault(phase+"/"+k,[]).append(t)
    route = differences["finish/route_solver_calls"][0]
    scalar = differences["begin/policy/_last_value"][0] - 1
    display = min(differences["begin/policy/"+f][0] for f in FIELDS)-1
    selected = sorted({display,display+1,route,scalar})
    targets = {l[t+1,"begin"]["policy/_last_value"] for l in (a,b) for t in (route,scalar)}
    candidates = scalar_candidates(targets,bins)
    windows = {}
    for t in selected:
        arms_data = {}
        for arm,p in arms.items():
            images = list((p/"merge_images").glob(f"*/{t}.jpg"))
            if len(images)!=1:
                raise ValueError("Image directory identity is ambiguous")
            l = ledgers[arm]
            v = l[t+1,"begin"]["policy/_last_value"]
            arms_data[arm] = dict(image_relative=str(images[0].relative_to(p)),jpg_sha256=digest(images[0].read_bytes()),
                                  sa=l[t,"finish"].get("route_solver_calls"), sa_draws=l[t,"finish"].get("cupy_draws"),
                                  observed=observers[arm][t],value_at_next_begin=v,
                                  recovered_selected_value=candidates.get(v))
        windows[t] = arms_data
    return dict(uid=uids.pop(),last_included_begin=cutoff,last_included_finish=cutoff-1,
                run_inputs=evidence,source_sha256=source,field_accesses=accesses,all_differences=differences,
                occurrence_decisions=dict(first_produced_display_difference=display,first_joint_sa_difference=route,
                                          first_selected_score_difference=scalar),
                windows=windows,float32_integer_bins=bins,
                comparison="Matched-step values after the first divergence are descriptive; acceptance remains the original full-prefix comparison.")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("control",type=Path)
    p.add_argument("treatment",type=Path)
    p.add_argument("--cutoff",type=int,default=39,help="Last included begin; this decision's finish is excluded")
    p.add_argument("--bins",nargs="+",type=int,default=[17,41],help="Integer parts of scalar scores to test")
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    result=run(args.control,args.treatment,args.cutoff,args.bins)
    if args.out:
        with args.out.open("x",encoding="utf-8") as f:
            json.dump(result,f,ensure_ascii=False,indent=2)
            f.write("\n")
    else:
        print(json.dumps(result,indent=2))
