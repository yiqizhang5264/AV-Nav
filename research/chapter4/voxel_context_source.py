"""Fit-only native LAVIS source grid extraction and passive voxel readout."""
import argparse
import ast
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time

PROTOCOL_HASH = "cf9aa2dabe6213330bc35c7faac02d62cf1ccdc889d304fc349a76e92f552dd1"
HISTORICAL = Path("/home/zyq/BeliefMapNav-repro/beliefmapnav_failure_research/experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json")
POLICY = Path("/home/zyq/BeliefMapNav-repro/c9800d0-gpu0-vqa-v2-fa7d56b")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def put(path, value):
    from tempfile import NamedTemporaryFile
    payload = json.dumps(value, sort_keys=True, allow_nan=False)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
        temp_path = Path(tmp.name)
        tmp.write(payload)
    try:
        os.link(temp_path, path)
    finally:
        temp_path.unlink()


def read_voxel_slots(state, indices):
    """Caller supplies active indices already looked up by deployed geometry."""
    import torch
    with torch.inference_mode():
        ids = torch.as_tensor(indices, dtype=torch.long, device=state.emb_keys.device)
        if ids.ndim != 1 or ids.numel() > 32 or (ids < 0).any() or (ids >= len(state.emb_keys)).any():
            raise ValueError("Expected up to 32 valid active buffer indices")
        keys = state.emb_keys[ids].to(dtype=torch.long)
        if (keys < 0).any() or (keys >= len(state.embedding_book)).any():
            raise ValueError("Invalid native embedding key")
        features = state.embedding_book[keys.to(state.embedding_book.device)]
        return dict(indices=ids.detach().cpu().clone(), keys=keys.detach().cpu().clone(),
                    valid=(keys != 0).detach().cpu().clone(), vectors=features.detach().cpu().clone())


def literal_priors(policy):
    mod = ast.parse(policy.read_text())
    for node in ast.walk(mod):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Attribute) and
                t.attr == "_objects_attributes_dict" for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError("Missing deployed attribute priors")


def patch_grid(image, mask):
    import numpy as np
    patches, fractions = [], []
    w, h = image.size
    for n in (1, 2, 4):
        masses = []
        for y in range(n):
            for x in range(n):
                bounds = (x*w//n, y*h//n, (x+1)*w//n, (y+1)*h//n)
                x0, y0, x1, y1 = bounds
                patches.append(image.crop(bounds))
                masses.append(mask[y0:y1, x0:x1].sum())
        fractions.append(np.asarray(masses, dtype=float)/mask.sum())
    yy, xx = np.nonzero(mask)
    patches.append(image.crop((int(xx.min()),int(yy.min()),int(xx.max())+1,int(yy.max())+1)))
    return patches, fractions


def extract(a):
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="2", OMP_NUM_THREADS="2")
    runtime = json.loads(HISTORICAL.read_text())
    os.chdir(POLICY)
    sys.path[:] = [str(POLICY), *filter(None, runtime["paths"])]
    import torch
    import numpy as np
    from PIL import Image
    from lavis.models import load_model_and_preprocess
    started = time.monotonic()
    cpu_start = time.process_time()
    torch.set_num_threads(2)
    assert digest((a.data/"protocol.json").read_bytes()) == PROTOCOL_HASH
    protocol = json.loads((a.data/"protocol.json").read_text())
    samples = protocol["samples"]
    assert len(samples) == len({r["row_sha256"] for r in samples}) == 288
    assert all(r["fold"] == "fit" for r in samples)
    a.out.mkdir(parents=True, exist_ok=False)
    priors_file = POLICY/"vlfm/policy/itm_policy.py"
    priors = literal_priors(priors_file)
    aliases = protocol["aliases"]
    categories = sorted(aliases)
    texts = sorted({s for v in priors.values() for group in v["attributes"] for s in group})
    m, vis, txt = load_model_and_preprocess("clip_feature_extractor", model_type="ViT-B-32",
                                          is_eval=True, device=torch.device("cpu"))
    weights = Path.home()/".cache/clip/ViT-B-32.pt"
    put(a.out/"provenance.json", dict(protocol=PROTOCOL_HASH, native_texts=texts,categories=categories,
        weights=str(weights), weight_sha256=digest(weights.read_bytes()), model_module=str(type(m)),
        torch=torch.__version__, device="cpu", threads=torch.get_num_threads(),
        source_hashes={str(p):digest(p.read_bytes()) for p in [priors_file,HISTORICAL,
            POLICY/"vlfm/mapping/openfusion/slam.py",POLICY/"vlfm/mapping/openfusion/state.py"]}))
    rows = []
    with torch.inference_mode(), (a.out/"features.jsonl").open("x") as handle:
        text_vectors = m.extract_features({"text_input":txt["eval"](texts)}).float()
        text_vectors = torch.nn.functional.normalize(text_vectors, dim=-1).numpy()
        np.save(a.out/"text_vectors.npy",text_vectors,allow_pickle=False)
        for ep in samples:
            folder = a.data/(ep["scene"]+"_"+str(ep["row_index"]))
            row = {k:ep[k] for k in ("scene","row_index","category","row_sha256")}
            if not (folder/"before_branches.json").is_file():
                row["status"] = "no_saved_cue"
            else:
                prefix = json.loads((folder/"before_branches.json").read_text())
                assert prefix["uid"] == ep["row_sha256"]
                im = Image.open(folder/"stay.png").convert("RGB")
                with np.load(folder/"stay.npz") as arr:
                    mask = arr["predicted_mask"]
                if (digest(np.asarray(im).tobytes()) != prefix["source_rgb_sha256"] or
                    digest(mask.tobytes()) != prefix["source_mask_sha256"]):
                    row["status"] = "source_hash_mismatch"
                elif not mask.any():
                    row["status"] = "empty_mask"
                else:
                    images, masses = patch_grid(im, mask)
                    t = torch.stack([vis["eval"](x) for x in images])
                    vec = m.extract_features({"image":t,"text_input":None}).float()
                    vec = torch.nn.functional.normalize(vec,dim=-1).numpy()
                    np.save(a.out/(ep["row_sha256"]+".npy"),vec,allow_pickle=False)
                    dots = vec @ text_vectors.T
                    scale_dots = [masses[0]@dots[:1], masses[1]@dots[1:5], masses[2]@dots[5:21], dots[21]]
                    query_values = []
                    for category in categories:
                        prior = priors[aliases[category]]
                        measures = []
                        for level, group in [(0,0),(1,1),(1,2),(2,3),(3,3)]:
                            ix = [texts.index(s) for s in prior["attributes"][group]]
                            measures.append(float(scale_dots[level][ix] @ np.asarray(prior["probability"][group])))
                        query_values.append(measures)
                    q = np.asarray(query_values)
                    ix = categories.index(ep["category"])
                    diff = q[ix] - np.delete(q,ix,axis=0).mean(axis=0)
                    row.update(status="usable", confidence=prefix["prefix"][-1]["target_boxes"][0]["confidence"],
                               mask_pixels=int(mask.sum()),source_rgb=prefix["source_rgb_sha256"],
                               source_mask=prefix["source_mask_sha256"],scores=dict(zip(
                                   ("room","region","neighbors","fine_word","roi_word"),diff.tolist())))
            rows.append(row)
            handle.write(json.dumps(row,sort_keys=True)+"\n")
            handle.flush()
    put(a.out/"seal.json",dict(status=Counter(r["status"] for r in rows), rows=len(rows),
        feature_sha256=digest((a.out/"features.jsonl").read_bytes()),wall_s=time.monotonic()-started,
        process_cpu_s=time.process_time()-cpu_start))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    extract(parser.parse_args())
