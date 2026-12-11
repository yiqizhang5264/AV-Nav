"""Display registered Habitat RGB for t262 and the two verified ground choices."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["anchor", "coverage", "classification", "out"]:
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    samples = [
        (args.anchor, "A   Initial view at t262", "YOLO couch 0.899   |   Qwen: yes"),
        (args.coverage, "B   Coverage: turn right 30°", "No target sofa pixels in the reached view"),
        (args.classification, "C   Classification: side_right2", "YOLO couch 0.889   |   Qwen: no"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.5))
    for panel, (path, title, result) in zip(axes, samples):
        with Image.open(path) as im:
            panel.imshow(im.convert("RGB"))
        panel.axis("off")
        panel.set_title(title, fontsize=12, loc="left", pad=9)
        panel.text(0, -0.07, result, transform=panel.transAxes, ha="left", fontsize=10)
    fig.suptitle("p53SfW6mjZe:42   ·   Actual Habitat camera observations", fontsize=15)
    fig.subplots_adjust(left=0.015, right=0.985, top=0.86, bottom=0.10, wspace=.05)
    if args.out.exists():
        raise FileExistsError(args.out)
    fig.savefig(args.out, dpi=130, facecolor="white", bbox_inches="tight", pad_inches=.12)
    plt.close(fig)


if __name__=="__main__":
    main()
