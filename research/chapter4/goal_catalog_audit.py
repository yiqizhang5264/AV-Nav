"""Quantify exact goal-label instances excluded by official HM3D goals, fit/dev scenes only."""
import argparse
import csv
import gzip
import json
from pathlib import Path

def normalize(label):
    return " ".join(label.lower().replace("_"," ").split())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path);p.add_argument("scene_root",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    records=[];seen=set()
    for name,fold in (("f288","fit"),("g60","development")):
        meta=json.loads((a.root/("ch4_source_views_20261211_"+name)/"protocol.json").read_bytes())
        aliases=meta["aliases"]
        scenes={s["scene"]:s for s in meta["samples"]}
        if seen & set(scenes):raise RuntimeError("overlapping split")
        seen.update(scenes)
        for scene,s in sorted(scenes.items()):
            with gzip.open(s["source"],"rt") as f:dataset=json.load(f)
            label_file=(a.scene_root/s["scene_path"]).parent/(scene+".semantic.txt")
            with label_file.open() as f:
                next(f);labels={int(row[0]):row[2] for row in csv.reader(f)}
            for target,alias in aliases.items():
                key=Path(s["scene_path"]).name+"_"+target
                goals={int(g["object_id"]) for g in dataset["goals_by_category"].get(key,[])}
                names={normalize(target),normalize(alias)}
                exact={k for k,v in labels.items() if normalize(v) in names}
                excluded=sorted(exact-goals);covered=sorted(exact&goals)
                records.append(dict(fold=fold,scene=scene,target=target,original_alias=alias,
                    published_goal_key_exists=key in dataset["goals_by_category"],official_legal_ids=len(goals),
                    exact_named_ids=len(exact),legal_exact_named_ids=len(covered),excluded_exact_named_ids=len(excluded),
                    excluded_id_list=excluded,goal_ids_absent_in_scene_semantics=sorted(goals-labels.keys())))
            del dataset
    def summary(rr):
        available=[r for r in rr if r["published_goal_key_exists"] and r["official_legal_ids"]>0]
        with_excluded=[r for r in available if r["excluded_exact_named_ids"]]
        return dict(scanned_scenes=len({r["scene"] for r in rr}),scene_target_cells=len(rr),
            scene_target_cells_with_official_goals=len(available),scenes_with_exclusions=len({r["scene"] for r in with_excluded}),
            cells_with_exclusions=len(with_excluded),exact_named_instances=sum(r["exact_named_ids"] for r in available),
            excluded_exact_named_instances=sum(r["excluded_exact_named_ids"] for r in available),
            official_goal_instance_ids_absent_from_semantic_txt=sum(len(r["goal_ids_absent_in_scene_semantics"]) for r in available))
    result={}
    for fold in ("fit","development"):
        subset=[r for r in records if r["fold"]==fold]
        result[fold]=dict(all=summary(subset),classes={cat:summary([r for r in subset if r["target"]==cat]) for cat in sorted({r["target"] for r in subset})})
    with (a.out/"scene_goal_cells.jsonl").open("x") as f:
        for r in records:f.write(json.dumps(r,allow_nan=False)+"\n")
    (a.out/"summary.json").write_text(json.dumps(result,indent=2));print({k:v["all"] for k,v in result.items()})


if __name__=="__main__":main()
