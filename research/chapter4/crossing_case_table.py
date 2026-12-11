"""Publish every arm and every returned box for all retrospectively selected crossing cases."""
import argparse
import json
from pathlib import Path

from masked_view_updates import digest, require, semantic_truth


def collect(source, analysis, panel):
    require((panel/"completed.json").is_file(), "unfinished case reviews")
    raw={r["row_sha256"]:r for r in map(json.loads,(source/"outcomes.jsonl").read_bytes().splitlines())}
    pairs={(r["row_sha256"],r["arm"]):r for r in map(json.loads,(analysis/"pairs.jsonl").read_bytes().splitlines())}
    rows=[]
    for path in sorted((panel/"reviews").glob("*.json")):
        review=json.loads(path.read_bytes())
        key,arm,idx=review["row_sha256"],review["arm"],review["box_index"]
        r=raw[key];pair=pairs[key,arm];endpoint=r["branches"][arm];dets=endpoint["detections"]
        folder=source/(r["scene"]+"_"+str(r["row_index"]))
        source_truth,instance=semantic_truth(r["branches"]["stay"]["detections"][0])
        require(source_truth=="true","crossing has no source identity")
        det=dets[idx] if dets else None
        source_iou=next((gt["mask_iou"] for gt in det["gt"] if int(gt["instance"])==instance),None) if det else None
        action=pair["methods"]["two_route"]
        verified=review["status"]=="reviewed" and review["parse_ok"] and review["parsed"]=="yes"
        img=folder/(arm+".png")
        rgba=endpoint["rgb_sha256"]
        require(rgba==review["rgb_sha256"],"RGB mismatch between policy and review")
        motions=endpoint["motions"];relative_yaw=sum(30*((m["action"]==2)-(m["action"]==3)) for m in motions)
        verdict=(review["parsed"] if review["parse_ok"] else "parse_failure") if review["status"]=="reviewed" else review["status"]
        rows.append(dict(scene=r["scene"],category=r["category"],row_index=r["row_index"],raw_episode_id=r["raw_episode_id"],
                         row_sha256=key,source_instance=instance,arm=arm,box_index=idx if det else None,
                         score=review.get("score"),qwen=verdict,historical_iou_with_source_instance=source_iou,
                         image_source=review.get("mask_origin"),native_detect_and_review=bool(det and det["confidence"]>=.8 and verified),
                         source_mask_link="same source" if arm=="stay" and idx==0 else
                             "projected overlap" if idx==0 and pair["geometry"]["associated"] else "not bound",
                         two_route_action=action["action"] if idx==action["endpoint_index"] else None,
                         commands=list(endpoint["commands"]),n_actions=len(motions),actual_m=sum(m["moved_m"] for m in motions),
                         reached=bool(endpoint["achieved"]),body_world_m=endpoint["body_world"],relative_command_yaw_deg=relative_yaw,
                         png=str(img),png_file_sha256=digest(img.read_bytes()),raw_rgb_sha256=rgba,
                         raw_depth_sha256=endpoint["depth_sha256"],mask_sha256=review.get("mask_sha256"),
                         request_sha256=review.get("request_sha256")))
    return rows


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",type=Path)
    ap.add_argument("--bundle",nargs=3,action="append",required=True,type=Path)
    args=ap.parse_args()
    records=[r for bundle in args.bundle for r in collect(*bundle)]
    args.out.mkdir(parents=True,exist_ok=False)
    with (args.out/"case_views.jsonl").open("x",encoding="utf8") as f:
        for r in records:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n")
    with (args.out/"ALL_CASE_VIEWS.md").open("x",encoding="utf8") as f:
        f.write("# 所有弱转强同实例前缀的实到机位\n\n")
        f.write("从每一折全体分支中回溯选取存在同实例跨 0.80 门槛的前缀。每个前缀列出全部互斥动作、所有返回框及无框结果。复核栏包括原检测门槛以下的强制询问。动作编码 1 前进、2 左转、3 右转。坐标是 Habitat 实测机体世界坐标，转角是相对源朝向的指令角。所有相机 RGB、深度、轮廓、请求哈希与原始图像路径见同目录 case_views.jsonl。\n\n")
        for k in dict.fromkeys(r["row_sha256"] for r in records):
            rr=[r for r in records if r["row_sha256"]==k];s=rr[0]
            f.write(f'## {s["scene"]} · 行 {s["row_index"]} · 原训练 episode {s["raw_episode_id"]} · {s["category"]} #{s["source_instance"]}\n\n')
            f.write("| 机位 / 框 | 分数 | Qwen | 对原实例 IoU | 实到 / 动作数 | XYZ (m) | 相对转角 | 表面绑定 / 两路送检 |\n|---|---:|---|---:|---|---|---:|---|\n")
            for v in rr:
                score=f'{v["score"]:.4f}' if v["score"] is not None else "—"
                ov=f'{v["historical_iou_with_source_instance"]:.3f}' if v["historical_iou_with_source_instance"] is not None else "—"
                if v["image_source"]=="regenerated_lower_box":ov+="†"
                coord=", ".join(f"{x:.3f}" for x in v["body_world_m"])
                idx=v["box_index"] if v["box_index"] is not None else "—"
                f.write(f'| {v["arm"]} / {idx} | {score} | {v["qwen"]} | {ov} | {"是" if v["reached"] else "否"} / {v["n_actions"]} | {coord} | {v["relative_command_yaw_deg"]}° | {v["source_mask_link"]} / {v["two_route_action"] or "—"} |\n')
            f.write("\n† 非首框仅保留历史 IoU，复核重建同一框的 SAM 掩码，原始像素逐点对应关系未保存。独立轨迹送检表示允许单独核验；策略对同一实例的归属仍未确证。\n\n")


if __name__=="__main__":
    main()
