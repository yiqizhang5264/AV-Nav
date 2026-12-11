"""Summarize all matched-seed camera outcomes against cheaper and longer direct approaches."""
import argparse
from collections import defaultdict
import json
from pathlib import Path


SEEDS=(173,419,811)
GROUPS={"stay/one step":{"stay","forward"},"longer forward + aim":{"ahead2_aim","ahead4_aim"},
        "rotation only":{"left","right"},"diagonal":{"diagonal_left","diagonal_right"},
        "side + aim":{"side_left2_aim","side_left4_aim","side_right2_aim","side_right4_aim"},
        "retreat + aim":{"retreat2_aim","retreat4_aim"}}


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("experiment",type=Path);ap.add_argument("out",type=Path)
    a=ap.parse_args();root=a.experiment
    if not (root/"completed.json").is_file():raise RuntimeError("incomplete real reviews")
    rows=list(map(json.loads,(root/"all_camera_costs.jsonl").read_bytes().splitlines()));grouped=defaultdict(list)
    for x in rows:grouped[x["key"]].append(x)
    summaries=[]
    for k,views in grouped.items():
        if len(views)!=14:raise ValueError("incomplete actual arm census")
        for j,seed in enumerate(SEEDS):
            for field in ("native_same","forced_same","native_wrong"):
                accepted=[r for r in views if r[field][j]]
                def arm_info(opts):
                    use=sorted((x for x in accepted if x["arm"] in opts),key=lambda x:(x["actions"],x["distance_m"],x["arm"]))
                    return [dict(arm=r["arm"],actions=r["actions"],distance_m=r["distance_m"]) for r in use]
                bundles={g:arm_info(options) for g,options in GROUPS.items()}
                direct=arm_info(GROUPS["stay/one step"]|GROUPS["longer forward + aim"])
                simple=arm_info(GROUPS["stay/one step"]|GROUPS["longer forward + aim"]|GROUPS["rotation only"])
                sides=bundles["side + aim"]
                summaries.append(dict(key=k,role=views[0]["role"],row_index=views[0]["row_index"],category=views[0]["category"],
                    seed=seed,rule=field,groups=bundles,best_direct=direct[:1],best_simple=simple[:1],best_any=arm_info({r["arm"] for r in views})[:1],
                    side_accepts_but_no_forward=bool(sides and not direct),side_accepts_but_no_simple=bool(sides and not simple),
                    side_cheaper_actions_than_forward=bool(sides and direct and sides[0]["actions"]<direct[0]["actions"])))
    a.out.mkdir(parents=True,exist_ok=False)
    with (a.out/"seed_costs.jsonl").open("x") as f:
        for r in summaries:f.write(json.dumps(r,allow_nan=False)+"\n")
    with (a.out/"ALL_VIEWS.md").open("x",encoding="utf8") as f:
        f.write("# 407 条前瞻性样本中新增三例及同类别对照的所有真实机位\n\n")
        f.write("同一前缀的 14 个动作方案互斥；每行只使用该分支实际到达的 RGB-D 和检测掩码，原位及每个动作的不同种子使用完全相同的图像与提示。Qwen 栏依次为173、419、811，未达与无框不调用。原门槛要求检测分 ≥0.80，强制送审弱框只用于诊断。距离为实际累计移动 m，动作数含转向和移动。\n\n")
        for k,views in grouped.items():
            s=views[0]
            f.write(f'## {s["scene"]} · 行 {s["row_index"]} · {s["category"]} · {s["role"]}\n\n')
            f.write("| 机位 | 实到 | 动作 | 米 | 分数 | 对源实例 IoU | 真值归属 | Qwen 173／419／811 | 原门槛同一合法接收 |\n|---|---|---:|---:|---:|---:|---|---|---:|\n")
            for r in views:
                score=f'{r["score"]:.3f}' if r["score"] is not None else "—"
                iou=f'{r["source_iou"]:.3f}' if r["source_iou"] is not None else "—"
                v=" / ".join({"yes":"Y","no":"N","unreached":"未达","no_endpoint_box":"无框","empty_mask":"空掩码"}.get(q,q) for q in r["qwen"])
                f.write(f'| {r["arm"]} | {"是" if r["achieved"] else "否"} | {r["actions"]} | {r["distance_m"]:.2f} | {score} | {iou} | {r["truth"]} | {v} | {sum(r["native_same"])}/3 |\n')
            f.write("\n")
    print(len(grouped),"prefixes",len(rows),"views",len(summaries),"paired comparisons")


if __name__=="__main__":main()
