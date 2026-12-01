"""Contact sheets of consecutive video RGB panels. Images belong in private scratch."""
import argparse
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--first", type=int, required=True)
    p.add_argument("--last", type=int, required=True)
    p.add_argument("--ffmpeg", default="ffmpeg")
    a = p.parse_args()
    if not 0 <= a.first <= a.last:
        p.error("invalid inclusive interval")
    a.output.mkdir(parents=True, exist_ok=False)
    width, height = 192, 144
    columns, rows = 6, 5
    per_sheet = columns * rows
    filter_spec = (f"select=between(n\\,{a.first}\\,{a.last}),"
                   f"crop=min(iw\\,ih*4/3):ih:0:0,scale={width}:{height}")
    result = subprocess.run([a.ffmpeg, "-v", "error", "-i", str(a.video), "-vf", filter_spec,
                             "-vsync", "0", "-threads", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"],
                            check=True, stdout=subprocess.PIPE)
    stride = width * height * 3
    length = a.last - a.first + 1
    if len(result.stdout) != length * stride:
        raise ValueError("video interval incomplete")
    for start in range(0, length, per_sheet):
        sheet = Image.new("RGB", (columns * width, rows * (height + 16)), "white")
        draw = ImageDraw.Draw(sheet)
        for relative in range(min(per_sheet, length - start)):
            offset = (start + relative) * stride
            frame = Image.frombytes("RGB", (width, height), result.stdout[offset:offset+stride])
            x = relative % columns * width
            y = relative // columns * (height + 16)
            draw.text((x+3, y), str(a.first + start + relative), fill="black")
            sheet.paste(frame, (x, y+16))
        sheet.save(a.output / f"{a.first+start:04d}.jpg", quality=93)


if __name__ == "__main__":
    main()
