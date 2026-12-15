"""P0-1: isolated two-view surface reliability experiment, CPU only.

Use only the one physical forward branch shared by all four archives. The
estimand is the first top mask's legal-instance match, not SR or a STOP.
No other endpoints are appended and no category/scene IDs enter the model.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

# These four HM3Dv1 train archives are the complete input allowlist.
DATA = {
    "f288": ("fit", 288, "cf9aa2dabe6213330bc35c7faac02d62cf1ccdc889d304fc349a76e92f552dd1",
             "6ad9360a703d5f9d5dc73e3ad8f345e4473b838a3fc3391cf165b8d0f2883684"),
    "h407": ("fit", 407, "c633d436cf0789bb579464fbd0e2c77674c92848e28ace9207604cadd57b10db",
             "2088bf3feb0e74d45465f0f97cff4f804c948e41aad2c13ace8b128df2e21b3c"),
    "g60": ("development", 60, "b3f1e4a1b319b8fa175fb6aed8c0ba4ff0289bee57e621be14e11eca3d3e4794",
            "cc90bc1e2492abf17d05d0f3dc9b44bb1036752c5a9bcd841386bc3608813246"),
    "dev180": ("development", 180, "07df299f13c93681a9e744cf4bfaad993d74dffe3865b6df1a67cd20e032cd5c",
               "77b7842a6be655b66735088979fefcf61571b124a79a5dd984e91c2dacc8f876"),
}
F = 320 / math.tan(math.radians(79/2))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read_cloud(path, branch, offset):
    with np.load(path, allow_pickle=False) as a:
        z = a["depth"]
        m = a["predicted_mask"].astype(bool)
    check(m.shape == z.shape == (480, 640) and hashlib.sha256(z.tobytes()).hexdigest()
          == branch["depth_sha256"], "RGB-D integrity")
    valid = m & np.isfinite(z) & (z > .5) & (z < 5.)
    y, x = np.where(valid)
    zz = z[y, x]
    points = np.column_stack(((x - 320)*zz/F, (240-y)*zz/F, -zz)) + offset
    # Source-camera coordinates. Preserve height differences on inclines.
    voxels = set(map(tuple, np.floor(points/.125+.5).astype(np.int32)))
    info = dict(sha=sha(path), cells=len(voxels), valid=len(x)/max(1,int(m.sum())),
                area=float(m.mean()), depth_m=float(np.median(zz)) if len(x) else None,
                border=bool(m[0].any() or m[-1].any() or m[:,0].any() or m[:,-1].any()))
    return voxels, info


def overlap(a, b):
    n = len(a & b)
    ab = n / max(1, len(a))
    ba = n / max(1, len(b))
    linked = min(ab, ba) >= .10 and max(ab, ba) >= .30
    return linked, ab, ba


def features(path, meta, row):
    a, b = (row["branches"][name] for name in ("stay", "forward"))
    prefix = row["prefix"][-1]
    check(a["commands"] == [] and b["commands"] == [1] and
          prefix["rgb_sha256"] == a["rgb_sha256"], "Camera pairing")
    qx, qy, qz, qw = meta["start_rotation"]
    check(qx == qz == 0, "Requires level starts")
    theta = 2*math.atan2(qy, qw) - math.pi*prefix["right_turns"]/6
    cs, sn = math.cos(theta), math.sin(theta)
    x,y,z = np.subtract(b["body_world"], a["body_world"])
    offset = [float(cs*x - sn*z), float(y), float(sn*x + cs*z)]
    if b["achieved"]:
        check(abs(offset[0]) < .01 and -.26 < offset[2] < -.18, "Forward transform")
    av, ai = read_cloud(path/"stay.npz", a, [0,0,0])
    first = float(a["detections"][0]["confidence"])
    state = ("blocked" if not b["achieved"] else "no_box" if not b["detections"] else
             "duplicate" if a["rgb_sha256"] == b["rgb_sha256"] else "observed")
    second, bv, bi = 0., set(), None
    if state == "observed":
        bv, bi = read_cloud(path/"forward.npz", b, offset)
        second = float(b["detections"][0]["confidence"])
    linked, ab, ba = overlap(av, bv)
    # Correlated surfaces count less. A missing second observation has zero weight.
    weight = (1 - ba) * bi["valid"] if linked else 0.
    return dict(state=state, source=ai, second=bi, a=first, b=second, offset=offset,
                linked=linked, a_overlap=ab, b_overlap=ba, novelty_weight=weight,
                raw=dict(single=first, maximum=max(first, second),
                         noisy_or=first + (1-first)*second,
                         linked_max=max(first, second) if linked else first,
                         linked_or=first + (1-first)*second if linked else first,
                         novel_mean=(first + weight*second)/(1+weight)))


def identity(branch):
    if not branch["detections"]:
        return "absent", None
    gt = branch["detections"][0]["gt"]
    hits = [v["instance"] for v in gt if v["mask_iou"] >= .5]
    if len(hits) == 1:
        return "matched", hits[0]
    if gt and max(v["mask_iou"] for v in gt) == 0:
        return "zero", None
    return "ambiguous", None


def collect(runs, key, uids, ids):
    fold, n, h1, h2 = DATA[key]
    root = runs/("ch4_dev180_source_20261212_a/endpoints" if key == "dev180"
                 else "ch4_source_views_20261211_" + key)
    protocol, archive = root/"protocol.json", root/"outcomes.jsonl"
    check(sha(protocol) == h1 and sha(archive) == h2, "Changed input " + key)
    samples = json.loads(protocol.read_text())["samples"]
    refs = {v["row_sha256"]: v for v in samples}
    check(len(refs) == len(samples) == n, "Incomplete registration")
    rows = []
    for t in map(json.loads, archive.open()):
        uid = t["row_sha256"]
        ref = refs.pop(uid)
        pair = (t["scene"], t["row_index"])
        check(ref["fold"] == fold and uid not in uids and pair not in ids and
              all(t[k] == ref[k] for k in ("category","row_index","scene")), "Identity")
        uids.add(uid)
        ids.add(pair)
        out = dict(group=key, fold=fold, key=uid, scene=t["scene"], row_index=t["row_index"],
                   category=t["category"], acquired=t["acquired"])
        if t["acquired"]:
            f = features(root/f'{t["scene"]}_{t["row_index"]}', ref, t)
            label, obj = identity(t["branches"]["stay"])
            dest, other = identity(t["branches"]["forward"])
            out.update(x=f, source_label=label, source_id=obj, b_label=dest, b_id=other,
                       weak=f["a"] < .80, y={"matched":1, "zero":0}.get(label))
        rows.append(out)
    check(not refs, "Unmeasured row")
    return rows


def vector(x, method):
    if method in x["raw"]:
        return [x["raw"][method]]
    a = x["source"]
    v = [x["a"], a["valid"], math.log1p(a["area"]*640*480), a["border"], a["depth_m"] or 0.]
    if method != "geom":
        seen = x["state"] == "observed"
        v.extend([seen, x["b"] - x["a"] if seen else 0.])
    if method in ("voxel", "voxel_novel"):
        v.extend([x["linked"], x["b"]-x["a"] if x["linked"] else 0.])
    if method == "voxel_novel":
        v.extend([x["novelty_weight"], x["novelty_weight"]*(x["b"]-x["a"])])
    return v


def sigmoid(v):
    return 1/(1+np.exp(-np.clip(v,-32,32)))


def fit(rows, name):
    # Fixed ridge logistic calibration. One independent observation per source episode.
    mat = np.array([vector(t["x"],name) for t in rows], float)
    y = np.array([t["y"] for t in rows])
    mu, sd = mat.mean(0), mat.std(0).clip(.01)
    design = np.column_stack((np.ones(len(y)), (mat - mu)/sd))
    coef = np.zeros(design.shape[1])
    penalty = 4.*np.eye(len(coef))
    penalty[0,0] = 0.
    for _ in range(50):
        p = sigmoid(design @ coef)
        h = (design.T*(p*(1-p))) @ design + penalty
        step = np.linalg.solve(h, design.T @ (p-y) + penalty @ coef)
        coef -= step
        if np.linalg.norm(step) < 1e-9:
            break
    check(np.linalg.norm(step) < 1e-8, "Model did not converge")
    return dict(coef=coef.tolist(), mean=mu.tolist(), sd=sd.tolist())


def predict(x, name, m):
    z = (np.array(vector(x,name))-m["mean"])/m["sd"]
    return float(sigmoid(np.dot(np.r_[1.,z], m["coef"])))


def metrics(rows, get, threshold):
    known = [t for t in rows if t["y"] is not None]
    p = np.array([get(t) for t in known])
    y = np.array([t["y"] for t in known])
    passed = p >= threshold
    tp, fp = int(y[passed].sum()), int((1-y[passed]).sum())
    pos, neg = int(y.sum()), int((1-y).sum())
    ranks = p[y==1,None] - p[y==0][None,:]
    return dict(n=len(y), tp=tp, fp=fp, tn=neg-fp, fn=pos-tp,
                accepted_ambiguous=sum(t["y"] is None and get(t)>=threshold for t in rows),
                precision=tp/(tp+fp) if tp+fp else None, recall=tp/pos if pos else None,
                auc=float(((ranks>0)+.5*(ranks==0)).mean()) if ranks.size else None,
                brier=float(np.mean((p-y)**2)) if len(y) else None)


def compare(rows, ref, arm):
    by_scene = {}
    for t in rows:
        y = t["y"]
        if y is None:
            continue
        v = by_scene.setdefault(t["scene"], [0.,0])
        v[0] += (t["probs"][arm]-y)**2 - (t["probs"][ref]-y)**2
        v[1] += 1
    if not by_scene:
        return None
    m = np.asarray(list(by_scene.values()))
    sample = m[np.random.default_rng(8231).integers(len(m),size=(5000,len(m)))].sum(1)
    return dict(scenes=len(m), delta_brier=float(m[:,0].sum()/m[:,1].sum()),
                scene_interval=np.quantile(sample[:,0]/sample[:,1],[.025,.975]).tolist())


def describe(rows):
    m = [t for t in rows if t["acquired"]]
    out = dict(registered=len(rows), scenes=len(set(t["scene"] for t in rows)),
               no_cue=len(rows)-len(m), acquired=len(m))
    for group, vals in (("all", m), ("weak", [t for t in m if t["weak"]]),
                        ("strong", [t for t in m if not t["weak"]])):
        pairs = [t for t in vals if t["x"]["linked"]]
        out[group] = dict(n=len(vals), labels=Counter(t["source_label"] for t in vals),
                          second=Counter(t["x"]["state"] for t in vals), linked=len(pairs),
                          linked_labels=Counter(t["source_label"] for t in pairs),
                          linked_same=sum(t["source_id"] is not None and t["source_id"]==t["b_id"] for t in pairs),
                          linked_changed=sum(t["source_id"] is not None and t["b_id"] is not None
                                             and t["source_id"]!=t["b_id"] for t in pairs),
                          linked_zero_both=sum(t["source_label"]==t["b_label"]=="zero" for t in pairs),
                          raw_at_080={k:metrics(vals,lambda t:t["x"]["raw"][k],.8)
                                      for k in (m[0]["x"]["raw"] if m else [])},
                          calibrated_at_050={k:metrics(vals,lambda t:t["probs"][k],.5)
                                             for k in (m[0]["probs"] if m else [])},
                          contrasts={a+"_vs_"+b:compare(vals,b,a) for a,b in
                                     (("voxel_novel","single"),("voxel_novel","geom"),
                                      ("voxel_novel","pair"),("voxel_novel","voxel"),
                                      ("novel_mean","maximum"))})
    return out


def run(runs, out):
    start = time.monotonic()
    out.mkdir(parents=True,exist_ok=False)
    save(out/"plan.json",dict(code=sha(Path(__file__)), commit=subprocess.check_output(
         ["git","rev-parse","HEAD"],text=True).strip(), argv=sys.argv, python=sys.version,
         executable=sys.executable, numpy=np.__version__, host=platform.node(), inputs=DATA,
         start_ns=time.time_ns(), training="fit only; all acquired top masks with unambiguous reference",
         prediction="First top mask has IoU >=0.5 with one legal instance vs no legal overlap. Other masks unresolved.",
         primary="Development weak-source Brier delta voxel_novel vs pair. Secondary comparisons exploratory.",
         controls="score >=.8 proxies exclude Qwen. Logistic predictions use fixed ridge 4, screen >=.5.",
         pairing="Original camera and measured forward only, never combine mutually exclusive sibling endpoints.",
         geometry="12.5 cm voxel cells, overlap proportions >=.1 both ways and >=.3 one way. Downweight correlated surfaces.",
         caution="Previously explored HM3Dv1 train archives. Not native stop, success, policy effect or sealed testing."))
    uids, ids = set(), set()
    fitrows = []
    for key in ("f288","h407"):
        fitrows.extend(collect(runs,key,uids,ids))
        print("collected",key,len(fitrows), flush=True)
    known = [t for t in fitrows if t.get("y") is not None]
    methods = [*known[0]["x"]["raw"],"geom","pair","voxel","voxel_novel"]
    models = {k:fit(known,k) for k in methods}
    save(out/"model.json", dict(fit_n=len(known), models=models))
    dev = []
    for key in ("g60","dev180"):
        dev.extend(collect(runs,key,uids,ids))
        print("collected",key,len(dev),flush=True)
    check(not {t["scene"] for t in fitrows} & {t["scene"] for t in dev}, "Scene leakage")
    rows = fitrows+dev
    with (out/"rows.jsonl").open("x") as f:
        for t in rows:
            if t["acquired"]:
                t["probs"] = {k:predict(t["x"],k,m) for k,m in models.items()}
            f.write(json.dumps(t,allow_nan=False)+"\n")
    summary = {k:describe([t for t in rows if t["group"]==k]) for k in DATA}
    summary.update(fit=describe(fitrows), development=describe(dev), model_sha=sha(out/"model.json"),
                   rows_sha=sha(out/"rows.jsonl"), elapsed_s=time.monotonic()-start)
    save(out/"summary.json", summary)
    print("complete",len(rows),summary["rows_sha"],flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",type=Path)
    p.add_argument("out",type=Path)
    args = p.parse_args()
    run(args.runs,args.out)
