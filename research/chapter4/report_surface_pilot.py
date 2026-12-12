"""Report four prespecified natural endpoint pairs from their returned actions and model draws."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def profile(path):
    rec = read(path)
    source = path.parent
    memory = lines(source / "ch4_surface_memory.jsonl")
    draws = lines(source / "draws.jsonl")
    cache = lines(source / "pilot_qwen_draws.jsonl")
    if [(q["seed"], q["answer_sha256"]) for q in draws] != [(q["seed"], q["answer_sha256"]) for q in cache]:
        raise ValueError(f"Unaccounted model call in {source}")
    prefix = lines(source / "prefix.jsonl")
    points = [q["gps"] for q in prefix]
    surface = [m for m in memory if m["event"] == "surface"]
    decisions = {m["t"]: m for m in memory if m["event"] == "decision"}
    native = read(source / "outcome.json")["metrics"]["metrics"]
    if prefix[-1]["action"] != 0 and len(prefix) != 500:
        raise ValueError("Episode stopped before budget or STOP")
    return dict(success=int(native["success"]), spl=float(native["spl"]), steps=len(prefix),
                path_m=rec.get("path_length_m"), final_distance_m=native.get("distance_to_goal"),
                last_action=prefix[-1]["action"], gps_dims=len(points[0]),
                calls=len(draws), cache_hits=sum(q["reused"] for q in cache),
                logical_service_s=sum(q["inference_s"] for q in cache),
                extra_sam_calls=sum(x["extra_sam"] for x in surface),
                measured=sum(x["measured"] for x in surface),
                decisions=decisions, actions=[q["action"] for q in prefix],
                decision_reasons=dict(Counter(q["reason"] for q in decisions.values())))


def assess(comp):
    row = read(comp)
    if row["status"] != "bound":
        return dict(status="unbound", reason=row["reason"])
    paths = [Path(row[key]) for key in ("control", "candidate")]
    if [digest(p) for p in paths] != [row["control_sha"], row["candidate_sha"]]:
        raise ValueError("Paired record has changed since the native audit")
    baseline, active = map(profile, paths)
    divergent = next((i for i, (a, b) in enumerate(zip(baseline["actions"], active["actions"])) if a != b), None)
    if divergent != row["first_changed_step"] or not row["prefix"]["predecision_inputs_equal"]:
        raise ValueError("First divergence disagrees with the official paired audit")
    attribution = None
    if divergent is not None:
        x, y = (p["decisions"].get(divergent) for p in (baseline, active))
        if not x or not y or (x["native"], x["proposed"]) != (y["native"], y["proposed"]):
            return dict(status="unbound", reason="At first divergence the passive and active native proposals differ")
        if [x["native"], y["proposed"]] != row["prefix"]["diverging_actions"]:
            return dict(status="unbound", reason="Recorded branch does not explain the first different action")
        attribution = dict(t=divergent, native=x["native"], commanded=y["proposed"], history=y["history"])
    elif baseline["actions"] != active["actions"]:
        return dict(status="unbound", reason="Unequal trace lengths without a registered changed action")
    for obj in (baseline, active):
        del obj["decisions"], obj["actions"]
    return dict(status="bound", baseline=baseline, candidate=active, attribution=attribution,
                delta_spl=active["spl"] - baseline["spl"], triggers=row["triggers"],
                changed_actions=row["changed_actions"], comparison_sha=digest(comp))


def report(run, destination):
    registration = read(run / "registration.json")
    protocol = read(run / "protocol.json")
    if digest(run / "registration.json") != protocol["registry_sha"]:
        raise ValueError("Registration changed")
    rows = []
    table = []
    for episode in registration["rows"]:
        offset = episode["offset"]
        comparison = run / f"{offset:03d}" / "comparison.json"
        status = assess(comparison) if comparison.exists() else dict(status="pending")
        rows.append(dict(uid=episode["uid"], category=episode["category"], **status))
        uid = f'{episode["scene"]}/{episode["row_index"]}'
        if status["status"] != "bound":
            label = "待完成" if status["status"] == "pending" else "配对未通过"
            table.append(f'| {uid} | {episode["category"]} | {label} | — | — | — | — |')
            continue
        left,right = status["baseline"],status["candidate"]
        first = status["attribution"]
        diff = str(first["t"]) if first else "相同"
        table.append(f'| {uid} | {episode["category"]} | {diff} | {left["success"]} → {right["success"]} | '
                     f'{left["spl"]:.3f} → {right["spl"]:.3f} | {left["steps"]} → {right["steps"]} | {left["calls"]} → {right["calls"]} |')
    good = [q for q in rows if q["status"] == "bound"]
    changed = sum(q["attribution"] is not None for q in good)
    recovered = sum(q["baseline"]["success"] < q["candidate"]["success"] for q in good)
    regressed = sum(q["baseline"]["success"] > q["candidate"]["success"] for q in good)
    positive = sum(q["delta_spl"] > 1e-7 for q in good)
    negative = sum(q["delta_spl"] < -1e-7 for q in good)
    if len(good) < len(rows):
        verdict = "尚无完整的四组有效配对结论。"
    elif not changed:
        verdict = "四对均未改变实际动作。这组数据没有检验到回看动作的终局效应，优先检查自然轨迹上可干预机会的覆盖率。"
    elif recovered > regressed:
        verdict = "本组出现净恢复，可以扩大到新开发场景做第二轮小样本配对。四个训练场景不足以估计全量 SR。"
    elif regressed > recovered or (not recovered and not positive):
        verdict = "本组未产生支持扩大终局实验的收益，先检查实际分叉是否重新取得并正确利用了目标证据。"
    else:
        verdict = "终局出现效率信号或收益与损失并存，优先独立复验有真实分叉的情形，尚不足以扩大到全量评估。"
    mean_spl = mean(q["delta_spl"] for q in good) if good else None
    totals = dict(registered=len(rows), bound=len(good), changed=changed, recovered=recovered,
                  regressed=regressed, positive_spl=positive, negative_spl=negative, mean_delta_spl=mean_spl)
    md = ["# 第四章近期表面回看的小规模自然终局配对", "", verdict, "",
          f'实跑样本为四个预先登记的 HM3D 训练场景，每场景一集。已核验 {len(good)}/{len(rows)} 对。'
          f'可归属到回看动作的分叉 {changed} 对，失败转成功 {recovered} 对，成功转失败 {regressed} 对。',
          "", "| 场景 / 原分片行号 | 目标 | 首个动作分叉步 | 成功 | SPL | 动作数 | 逻辑复核次数 |",
          "|---|---|---:|---:|---:|---:|---:|", *table, "",
          "每格按被动对照 → 主动回看排列。两条轨迹均从原起点运行到自然 STOP 或 500 步上限。"
          "首次满足普通探索、当前无框、近 12 个动作内有同楼层实测表面且转向非零时，候选策略至多执行三次 30° 转向。每集只消耗一次机会。"
          "原位重新发现目标后，后续接近与停车均交回原策略。", "",
          "两臂都计算同一候选观测，只有主动臂有权替换动作。完全相同的 Qwen 请求和抽样种子共享一次真实答复。"
          "表中复核次数包含共享答复，原始延时、真实调用数及附加分割调用保留在逐集 JSON 中。", "",
          f'运行目录为 `{run}`，实施提交为 `{protocol["commit"]}`。', ""]
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "report.md").write_text("\n".join(md), encoding="utf-8")
    (destination / "results.json").write_text(json.dumps(dict(summary=totals, verdict=verdict, rows=rows), ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    report(args.run, args.destination)
