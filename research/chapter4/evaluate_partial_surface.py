"""Evaluate frozen partial-surface predictions independently of their construction."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from summarize_source_views import identified, successful


def main(args):
    dump=json.loads(args.predictions.read_bytes())
    protocol=json.loads((args.run/"protocol.json").read_bytes())
    if dump["manifest_sha256"]!=protocol["manifest_sha256"] or dump["fold"]!=protocol["folds"]:
        raise ValueError("Prediction manifest mismatch")
    actual={v["row_sha256"]:v for v in (
        json.loads(line) for line in (args.run/"outcomes.jsonl").read_bytes().splitlines())}
    if len(actual)!=len(dump["rows"]) or set(actual)!={r["uid"] for r in dump["rows"]}:
        raise ValueError("Episode keys do not agree")
    methods=defaultdict(Counter)
    selected=defaultdict(Counter)
    matched=[]; measured_gain=0
    for pred in dump["rows"]:
        row=actual[pred["uid"]]
        if row["acquired"]!=pred["triggered"]:
            raise ValueError("Trigger disagreement")
        if not row["acquired"]:
            continue
        obs=row["branches"]
        if (row["prefix"][-1]["rgb_sha256"]!=pred["source_rgb"] or
                {k:o["commands"] for k,o in obs.items()}!=pred["commands"]):
            raise ValueError("Predicted observation identity or native command plan mismatch")
        src=identified(obs["stay"])
        matched.append(src is not None)
        measured_gain+=int(not successful(obs["stay"]) and any(successful(b) for b in obs.values()))
        choices={**pred["choices"],"stay":"stay","forward":"forward"}
        for method,choice in choices.items():
            o=obs[choice]; base=successful(obs["stay"])
            count=methods[method]
            selected[method][choice]+=1
            count.update(dict(triggered=1,moved=choice!="stay",achieved=o["achieved"],
                              commands=len(o["commands"]),any_match=successful(o),
                              gain_over_stay=not base and successful(o),loss_vs_stay=base and not successful(o)))
            if src is not None:
                count.update(dict(verified_initial_instance=1,same_match=successful(o,src),
                    same_gain=not successful(obs["stay"],src) and successful(o,src),
                    same_loss=successful(obs["stay"],src) and not successful(o,src)))
    final=dict(episodes=len(actual),triggers=len(matched),source_iou_verified=sum(matched),oracle_additional=measured_gain,
               methods=methods,choices=selected,manifest=dump["manifest_sha256"],
               predictions_sha256=hashlib.sha256(args.predictions.read_bytes()).hexdigest(),
               endpoints="Requires achieved planned move + YOLO >=0.8 + SAM mask IoU >=0.50 to a legal instance; no Qwen, STOP or SR. Methods with _per_cost charge one plus all native commands.")
    with args.out.open("x") as f:json.dump(final,f,indent=2,allow_nan=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("predictions",type=Path)
    p.add_argument("out",type=Path)
    main(p.parse_args())
