"""Prepare outcome-masked annotated-RGB windows for the fixed 12-case pilot. CPU only."""
import argparse
import csv
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path

from PIL import Image


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def six_steps(first, center, last):
    if not (0 <= first <= center <= last) or last - first + 1 < 6:
        raise ValueError(f"Window cannot supply six distinct frames: {first}, {center}, {last}")
    # Force inclusion of both endpoints and the decision under review. Fill the
    # remaining slots by maximizing time coverage; break ties in temporal order.
    selected = {first, center, last}
    while len(selected) < 6:
        candidates = (t for t in range(first, last+1) if t not in selected)
        selected.add(max(candidates, key=lambda t: min(abs(t-s) for s in selected)))
    return sorted(selected)


def write_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def make_rgb(src, dest):
    raw = src.read_bytes()
    with Image.open(BytesIO(raw)) as im:
        # Upstream uses int(orig_width * new_height / orig_height) in both
        # compositor branches. The audited camera resolution is 640 x 480.
        h = im.height
        w = int(640*h/480)
        if im.width <= w or h < 100:
            raise ValueError(f"Unexpected composite dimensions at {src}")
        panel = im.crop((0, 0, w, h)).convert("RGB")
        masked = max(56, math.ceil(0.06*h))  # baseline text_height + 20, baseline and thickness
        panel.paste((96,96,96), (0,0,w,masked))
        image = panel.resize((640,480), Image.Resampling.LANCZOS)
        # From a fresh image so source metadata and EXIF cannot carry filenames.
        clean = Image.new("RGB", image.size)
        clean.paste(image)
        clean.save(dest, quality=92)
        return dict(source_sha256=sha(raw), packet_sha256=sha(dest.read_bytes()),
                    composite_width=im.width, composite_height=h, rgb_width=w, masked_source_rows=masked)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pilot", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=20261202)
    args = p.parse_args()
    with args.pilot.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 12 or len({r["episode_uid"] for r in rows}) != 12:
        raise ValueError("Expected 12 unique selected episodes")
    ordered = sorted(rows, key=lambda r: sha(f"{args.seed}|display|{r['episode_uid']}".encode()))
    jobs = []
    for i, r in enumerate(ordered, 1):
        first, center, last = [int(r[k]) for k in ("first_window_step", "center_step", "last_window_step")]
        for display_no, step in enumerate(six_steps(first, center, last), 1):
            src = Path(r["original_image_dir"]) / f"{step}.jpg"
            if not src.is_file() or src.stat().st_size == 0:
                raise ValueError(f"Missing source image {src}")
            jobs.append((f"W{i:02}", r, step-first, display_no, step, src))
    args.out.mkdir(parents=True, exist_ok=False)
    reviewer, private = args.out/"reviewer", args.out/"private"
    reviewer.mkdir()
    private.mkdir(mode=0o700)
    annotations, keys = [], []
    for anon, r, relative, number, step, source in jobs:
        folder = reviewer/anon
        folder.mkdir(exist_ok=True)
        name = f"frame_{number:02}.jpg"
        metadata = make_rgb(source, folder/name)
        annotations.append(dict(window=anon, target=r["target_category"], frame=number,
                                offset_from_window_start=relative, target_appearance="",
                                visible_overlay="", ambiguity_or_occlusion="", notes=""))
        keys.append(dict(window=anon, frame=number, relative_step=relative, target=r["target_category"],
                         episode_uid=r["episode_uid"], role=r["side"], slot=r["slot"],
                         comparison_uid=r["comparison_uid"], decision_step=step,
                         center_step=r["center_step"], source_image=str(source), **metadata))
    write_csv(reviewer/"worksheet.csv", annotations)
    write_csv(private/"key.csv", keys)
    (reviewer/"READ_FIRST.txt").write_text(
        "每个窗口六张图按时间排列。offset_from_window_start 是相对首步的动作数，相邻展示画面可能跳步。\n"
        "先独立填写 target_appearance（看起来有目标／未见／不确定），再填写 visible_overlay"
        "（有叠加框或轮廓／未见／不确定）。记录遮挡、模糊、局部可见或顶部遮盖。\n"
        "左侧相机面板含原策略的检测叠加。顶部灰条遮盖合成图标题。"
        "画面不能确定合法实例身份、检测门控或系统内部信念。\n", encoding="utf-8")
    with (private/"provenance.json").open("x", encoding="utf-8") as f:
        json.dump(dict(seed=args.seed, input_sha256=sha(args.pilot.read_bytes()), windows=len(rows),
                       frames=len(jobs), reviewer_scope="Original annotated RGB, without composite maps/title or outcome metadata",
                       selection="Both endpoints plus center; fill by largest distance to the nearest selected step; ties earliest."), f, indent=2)
    print(json.dumps({"windows":len(rows), "frames":len(jobs), "private_key":"private/key.csv"}))


if __name__ == "__main__":
    main()
