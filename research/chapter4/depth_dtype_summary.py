"""Finish the sealed two-frame census; pairs without both source views stay pending."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np


def summarize(frames):
    n=lambda k:sum(r[k] for r in frames)
    vector=lambda k:np.array([r[k] for r in frames]).sum(axis=0).tolist()
    rank=lambda k:dict(cases_with_changed_top10=sum(r[k]["topk_overlap"]<r[k]["top_k"] for r in frames if r[k]["n"]),
        total_top10_overlap=sum(r[k]["topk_overlap"] for r in frames if r[k]["n"]),
        total_top10_size=sum(r[k]["top_k"] for r in frames if r[k]["n"]))
    eligible=[r["source_roi_group_cosine_signed_change"] for r in frames if r["source_roi_group_cosine_signed_change"]]
    absg=[r["source_roi_group_cosine_abs_change"] for r in frames if r["source_roi_group_cosine_abs_change"]]
    return dict(n=len(frames),cells=n("n_mapped_cells"),current_projected=n("projected_cells"),
        source_roi_cells=n("source_roi_cells"),source_roi_nonempty=len(eligible),
        retained_key_changes=vector("retained_keys_changed"),source_roi_key_changes=vector("retained_keys_changed_in_source_roi"),
        native_revisit_wins=np.array([r["native"]["revisits_quality_wins"] for r in frames]).sum(0).tolist(),
        float_revisit_wins=np.array([r["float"]["revisits_quality_wins"] for r in frames]).sum(0).tolist(),
        revisited_cells=sum(r["native"]["revisited_cells"] for r in frames),
        disagree_revisit=vector("revisit_winner_decision_changed"),native_room_output=n("room_label_denominator"),
        changed_room_output=n("room_labels_changed"),source_roi_changed_room_output=n("room_labels_changed_in_source_roi"),
        change_submeter_pixels=vector("keys_changed_in_submeter_pixels"),change_other_pixels=vector("keys_changed_in_at_least_1m_pixels"),
        source_roi_equal_case_average_signed=(np.mean(eligible,axis=0).tolist() if eligible else None),
        source_roi_equal_case_average_abs=(np.mean(absg,axis=0).tolist() if absg else None),
        raw_rank=rank("raw_target_prior_rank"),gain_rank=rank("voxel_gain_rank_in_height_range"),
        gain_gate_disagree=sum(r["semantic_gain_gate"]["disagreement"] for r in frames),
        cube_checks=n("cube_checks"))


def main(a):
    cases=json.loads(a.cases.read_text());out={}
    for fold,rows in cases.items():
        if len(rows)!=6 or len({r["row_sha256"] for r in rows})!=6:raise ValueError("Incomplete 6-class panel")
        actual=[json.loads((a.results/(r["row_sha256"]+".json")).read_text()) for r in rows]
        if any(x["row_sha256"]!=r["row_sha256"] or len(x["frames"])!=2 for r,x in zip(rows,actual)):
            raise ValueError("Replay row mismatch")
        out[fold]={name:summarize([r["frames"][i] for r in actual]) for i,name in enumerate(("stay","left"))}
        out[fold]["cases"]=[dict(scene=r["scene"],category=r["category"],row_sha256=r["row_sha256"]) for r in rows]
    with (a.results/"summary.json").open("x") as f:json.dump(out,f,indent=2,allow_nan=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--cases",type=Path,required=True);p.add_argument("--results",type=Path,required=True)
    main(p.parse_args())
