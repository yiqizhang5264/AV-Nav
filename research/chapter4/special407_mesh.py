"""Check the physical class of all 84 registered pose masks using independent scene references."""
import argparse
import gzip
import json
from pathlib import Path

from full_panel_mesh import evaluate
from semantic_mesh_audit import SemanticScene
from lockbox_top_reviews import aliases_for


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("source","scene_root","registration","prior","out"):p.add_argument(n,type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    cases={r["row_sha256"]:r for r in map(json.loads,(a.source/"outcomes.jsonl").open())}
    pr=json.loads((a.source/"protocol.json").read_bytes());samples={r["row_sha256"]:r for r in pr["samples"]}
    aliases=aliases_for(pr,[a.prior]);subjects=json.loads(a.registration.read_bytes())["subjects"]
    controls=[]
    for s in subjects:
        k=s["key"];case=cases[k];sm=samples[k]
        mesh=SemanticScene((a.scene_root/sm["scene_path"]).parent,case["scene"])
        with gzip.open(sm["source"],"rt") as f:episodes=json.load(f)["episodes"]
        optional=[(sum(b["legal_pixels"].values()),other,arm) for other,c in cases.items()
                  if other!=k and c["scene"]==case["scene"] and c["acquired"]
                  for arm,b in c["branches"].items() if b["achieved"] and sum(b["legal_pixels"].values())>0]
        ref=None
        if optional:
            _,other,arm=max(optional);c=cases[other]
            ref=evaluate(a.source,samples[other],c,arm,episodes[c["row_index"]],mesh,aliases)
        controls.append(dict(row_sha256=k,role=s["role"],reference=ref))
        with (a.out/(k+".jsonl")).open("x") as f:
            for arm in case["branches"]:
                x=evaluate(a.source,sm,case,arm,episodes[case["row_index"]],mesh,aliases)
                x.update(independent_scene_control=ref["geometry_and_pixel_counts_match"] if ref else None)
                f.write(json.dumps(x,allow_nan=False)+"\n")
    with (a.out/"controls.json").open("x") as f:json.dump(controls,f,indent=2,allow_nan=False)
    print("finished",len(subjects),"registered cases")


if __name__=="__main__":main()
