"""One training image as the networks receive it (dataloader_crop: 256 x 256 mm at
1 x 1 mm, the central 64 slices of 2.5 mm, T2 divided by the median intensity
inside the body, no augmentation), with one annotator's prostate mask on top:
the axial slice through the middle of the prostate.

Run from scripts/:  python plot_preprocessed_example.py [--index 0]
Writes figures/preprocessed_example.{png,pdf,eps}.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import dataloader_crop
from method_io import root_dir


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--index", type=int, default=0, help="Training sample (patient, annotator) index.")
    p.add_argument("--out", default=os.path.join("figures", "preprocessed_example.png"))
    args = p.parse_args()

    train_loader, _ = dataloader_crop.get_dataloaders(
        root_dir=os.environ.get("LUNDPROBE_ROOT", root_dir), batch_size=1, num_workers=0,
        dataset_type="basePart", target_class="prostate")
    base = train_loader.dataset.ds                 # before augmentation
    entry = base.data[args.index]
    item = base[args.index]
    img = np.asarray(item["image"])[0]                              # (256, 256, 64)
    mask = np.asarray(item["prostate"])[0]                          # voxel fractions
    annotator = os.path.basename(entry["prostate"]).split("mask_prostate_")[-1].split(".nii")[0]

    cz = int(np.median(np.where(mask >= 0.5)[2]))
    lo, hi = np.percentile(img[img > 0], (1, 99))

    # The axial slice through the middle of the prostate, the full 256 x 256 mm field of view.
    im, m = img[:, :, cz].T, mask[:, :, cz].T
    fig, ax = plt.subplots(figsize=(5, 5), layout="constrained")
    g = np.clip((im - lo) / (hi - lo), 0, 1)[..., None]
    red = np.array([0.85, 0.15, 0.15])
    a = 0.45 * np.clip(m, 0, 1)[..., None]               # blended to opaque RGB: EPS has no transparency
    ax.imshow((1 - a) * g + a * red, interpolation="none")
    ax.contour(m, levels=[0.5], colors=[red], linewidths=1.2)
    ax.set_xticks([]); ax.set_yticks([])
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    for ext, kw in ((".png", {"dpi": 200}), (".pdf", {}), (".eps", {"dpi": 300})):
        fig.savefig(os.path.splitext(args.out)[0] + ext, bbox_inches="tight", **kw)
    print("saved", args.out, "| patient", os.path.basename(os.path.dirname(os.path.dirname(entry["image"]))),
          "| annotator", annotator, "| image range", float(img.min()), float(img.max()))


if __name__ == "__main__":
    main()
