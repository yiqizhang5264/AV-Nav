"""Read a failure-video manifest and audit a seeded endpoint-stratified pilot."""
import argparse
import csv
import hashlib
import json
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path


def sample(records, seed, per_label, sentinels):
    groups = defaultdict(list)
    by_key = {}
    for record in records:
        key = (record["scene"], str(record["episode_id"]))
        if key in by_key:
            raise ValueError(f"repeated manifest key {key}")
        by_key[key] = record
        groups[record["failure_reason"]].append(key)
    selected = {}
    for label, keys in sorted(groups.items()):
        def priority(key):
            return hashlib.sha256(json.dumps([seed, label, *key]).encode()).digest()
        for key in sorted(keys, key=priority)[:per_label]:
            selected[key] = "random_within_endpoint"
    for key in sentinels:
        pair = tuple(key.rsplit(":", 1))
        if pair not in by_key:
            raise ValueError(f"sentinel missing from manifest {key}")
        selected[pair] = selected.get(pair, "purposive")
    return [(by_key[key], role) for key, role in selected.items()]


def probe(path, ffprobe):
    result = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                             "stream=width,height,codec_name,nb_frames,r_frame_rate", "-of", "json",
                             str(path)], check=True, capture_output=True)
    return json.loads(result.stdout)["streams"][0]


def extract_panels(path, numbers, ffmpeg, scratch, uid):
    from PIL import Image, ImageDraw
    folder = scratch / uid
    folder.mkdir()
    expression = "+".join(f"eq(n\\,{n})" for n in numbers)
    # Decode in presentation order. A filename here is not a simulator timestep.
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        pattern = str(Path(tmp) / "%03d.png")
        subprocess.run([ffmpeg, "-v", "error", "-i", str(path), "-an", "-vf", "select=" + expression,
                        "-vsync", "0", "-threads", "1", pattern], check=True)
        images = sorted(Path(tmp).glob("*.png"))
        if len(images) != len(numbers):
            raise ValueError(f"{uid} decoded {len(images)} of {len(numbers)} requested frames")
        sheet = Image.new("RGB", (360 * len(images), 300), "white")
        draw = ImageDraw.Draw(sheet)
        for i, (image, n) in enumerate(zip(images, numbers)):
            with Image.open(image) as frame:
                # The reproduction places the RGB panel first. Encodes may pad or resize the
                # composite. Also keep the full selected frame for reviewing titles/layouts.
                frame.save(folder / f"{n}.jpg", quality=94)
                panel = frame.crop((0, 0, min(frame.width, round(frame.height * 4 / 3)), frame.height))
                panel.thumbnail((360, 270))
                sheet.paste(panel, (360 * i, 22))
            draw.text((360 * i + 3, 3), f"{uid}  frame {n}", fill="black")
        sheet.save(folder / "review.jpg", quality=92)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("output", type=Path, help="new directory for the small CSV and provenance")
    p.add_argument("--scratch", type=Path, required=True, help="new private directory for sampled image panels")
    p.add_argument("--ffmpeg", default="ffmpeg")
    p.add_argument("--ffprobe", default="ffprobe")
    p.add_argument("--seed", type=int, default=20261201)
    p.add_argument("--per-label", type=int, default=1)
    p.add_argument("--sentinel", action="append", default=[], metavar="SCENE:ID")
    p.add_argument("--frames", type=int, default=5)
    a = p.parse_args()
    if a.per_label < 1 or a.frames < 2:
        p.error("--per-label >= 1 and --frames >= 2 are required")
    raw = a.manifest.read_bytes()
    records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    selected = sample(records, a.seed, a.per_label, a.sentinel)
    a.output.mkdir(parents=True, exist_ok=False)
    a.scratch.mkdir(parents=True, exist_ok=False)
    fields = ["scene","episode_id","failure_reason","sample_role","source","video","manifest_frames",
              "container_frames","width","height","fps","codec","review_frame_ordinals"]
    with (a.output / "video_pilot.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        for record, role in selected:
            path = (a.manifest.parent / record["video"]).resolve()
            if not path.is_relative_to(a.manifest.parent.resolve()):
                raise ValueError(f"video outside asset root {path}")
            s = probe(path, a.ffprobe)
            length = int(s["nb_frames"])
            if length < 1 or length != int(record["frame_count"]):
                raise ValueError(f"manifest/container length disagreement {path}")
            numbers = sorted({round(i * (length - 1) / (a.frames - 1)) for i in range(a.frames)})
            uid = path.stem
            extract_panels(path, numbers, a.ffmpeg, a.scratch, uid)
            writer.writerow({**{k: record[k] for k in ("scene","episode_id","failure_reason","source","video")},
                             "sample_role":role, "manifest_frames":record["frame_count"],
                             "container_frames":length, "width":s["width"], "height":s["height"],
                             "fps":s["r_frame_rate"], "codec":s["codec_name"],
                             "review_frame_ordinals":json.dumps(numbers)})
    metadata = {"seed":a.seed,"per_label":a.per_label,"requested_sentinels":a.sentinel,
                "manifest_sha256":hashlib.sha256(raw).hexdigest(),"manifest_entries":len(records),
                "n_reviewed_files":len(selected),"frames_per_video":a.frames,
                "frame_convention":"0-based video presentation ordinal",
                "ffmpeg":subprocess.check_output([a.ffmpeg,"-version"], text=True).splitlines()[0],
                "ffprobe":subprocess.check_output([a.ffprobe,"-version"], text=True).splitlines()[0]}
    (a.output / "provenance.json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
