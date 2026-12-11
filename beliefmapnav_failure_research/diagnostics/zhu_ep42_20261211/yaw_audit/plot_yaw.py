"""Plot real RGB observations and target pixel counts for the same-center yaw branches."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial", type=Path)
    parser.add_argument("left30", type=Path)
    parser.add_argument("left60", type=Path)
    parser.add_argument("right30", type=Path)
    parser.add_argument("truth", type=Path)
    parser.add_argument("chinese_font", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    records = json.loads(args.truth.read_bytes())["records"]
    lookup = {r["name"]: r for r in records}
    titles = ["原始机位 t262", "原地左转 30°", "原地左转 60°", "原地右转 30°"]
    views = [("history_262",args.initial), ("left30",args.left30),
             ("left60",args.left60), ("right30",args.right30)]
    font = FontProperties(fname=args.chinese_font)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4))
    for ax, (name,path), title in zip(axes, views, titles):
        with Image.open(path) as image:
            ax.imshow(image.convert("RGB"))
        ax.axis("off")
        ax.set_title(title,fontproperties=font,fontsize=15)
        row = lookup[name]
        pixels = row["target_pixels"]
        ax.text(.0, -.09, f"目标沙发  {pixels:,} 像素",transform=ax.transAxes,fontproperties=font,fontsize=12)
    fig.suptitle("p53SfW6mjZe:42   |   光心不动，只改变朝向",fontproperties=font, fontsize=17)
    fig.subplots_adjust(left=.012,right=.988,top=.83,bottom=.12,wspace=.04)
    if args.out.exists():
        raise FileExistsError(args.out)
    fig.savefig(args.out,dpi=135,bbox_inches="tight",pad_inches=.15)
    plt.close(fig)


if __name__=="__main__":
    main()
