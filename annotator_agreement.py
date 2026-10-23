"""Inter-annotator segmentation agreement on the test set: each annotator's mask
against the annotators' consensus, with the same metrics and settings as the
methods in evaluate_all.py (crop geometry, 1 x 1 x 2.5 mm):

    Dice, HD95 (mm), sDice (tolerance 1 mm prostate / 3 mm urethra)
        the annotator's mask (voxel fraction >= 0.5) against the consensus
        (mean of the annotators >= 0.5)
    Soft Dice
        2 sum min(m, t) / (sum m + sum t) of the annotator's mask m (voxel
        fractions) against the consensus mean t

Two consensus definitions:
    all9   the mean of all nine annotators, the annotator included (the same
           reference the methods are scored against)
    loo    leave-one-out: the mean of the other eight annotators, so the
           annotator is not part of its own reference

Per patient, the metric is averaged over the annotators; the summary gives the
mean +- 1.96 standard error over patients, for all test patients and for the
five development patients.

Run from scripts/:  python annotator_agreement.py
Writes results_arrhenius/annotator_agreement_per_case.csv and _summary.csv.
"""
import os

import numpy as np
import pandas as pd
import torch
from monai.metrics import HausdorffDistanceMetric, SurfaceDiceMetric
from tqdm import tqdm

import dataloader_crop
from method_io import DEV_PATIENTS, ORGANS, case_patient_id, root_dir
from plot_slice_strips import annotator_names

SPACING = tuple(float(s) for s in dataloader_crop.TARGET_SPACING)
SURFACE_DICE_THRESHOLDS = {"prostate": 1.0, "urethra": 3.0}   # mm, as evaluate_all.py
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_arrhenius")


def dice(a, b, eps=1e-6):
    return float((2 * (a * b).sum() + eps) / (a.sum() + b.sum() + eps))


def soft_dice(m, t):
    m, t = m.double(), t.double()
    den = m.sum() + t.sum()
    return float(2 * torch.minimum(m, t).sum() / den) if den > 0 else float("nan")


def hd95(a, b):
    # as evaluate_all.compute_hd: (1, 1, H, W, D) binary maps
    metric = HausdorffDistanceMetric(include_background=False, percentile=95,
                                     reduction="mean", distance_metric="euclidean")
    metric(a[None, None], b[None, None], spacing=SPACING)
    return metric.aggregate().item()


def surface_dice(a, b, thr):
    # as evaluate_all.compute_surface_dice
    metric = SurfaceDiceMetric(include_background=False, class_thresholds=[thr], reduction="mean")
    metric(a[None, None], b[None, None], spacing=SPACING)
    return metric.aggregate().item()


def main():
    ds = dataloader_crop.get_dataloaders(root_dir=os.environ.get("LUNDPROBE_ROOT", root_dir),
                                         batch_size=1, num_workers=0,
                                         dataset_type="extendedPart").dataset
    rows = []
    for idx in tqdm(range(len(ds.data)), desc="patients"):
        entry = ds.data[idx]
        pid = case_patient_id(entry)
        item = ds[idx]
        for organ in ORGANS:
            masks = item[organ][:, 0].float()                  # (N, H, W, D) voxel fractions
            names = annotator_names(entry[organ], organ)
            n = len(masks)
            total = masks.sum(0)
            for a in range(n):
                m = masks[a]
                m_bin = (m >= 0.5).float()
                for kind, t in (("all9", total / n), ("loo", (total - m) / (n - 1))):
                    t_bin = (t >= 0.5).float()
                    rows.append({
                        "patient": pid, "case": f"case_{idx}_b0", "organ": organ, "annotator": names[a],
                        "consensus": kind,
                        "dice": dice(m_bin, t_bin),
                        "hd95": hd95(m_bin, t_bin),
                        "surface_dice": surface_dice(m_bin, t_bin, SURFACE_DICE_THRESHOLDS[organ]),
                        "soft_dice": soft_dice(m, t),
                    })
    df = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, "annotator_agreement_per_annotator.csv"), index=False)

    # Mean over the annotators per patient, then mean +- 1.96 SE over patients.
    keys = ["dice", "hd95", "surface_dice", "soft_dice"]
    per_case = df.groupby(["consensus", "organ", "patient"])[keys].mean().reset_index()
    per_case.to_csv(os.path.join(OUT, "annotator_agreement_per_case.csv"), index=False)
    out = []
    for subset, sel in (("all test patients", per_case),
                        ("5 development patients", per_case[per_case.patient.isin(DEV_PATIENTS)])):
        for (kind, organ), g in sel.groupby(["consensus", "organ"]):
            row = {"patients": subset, "n": len(g), "consensus": kind, "organ": organ}
            for k in keys:
                v = g[k].dropna().to_numpy()
                row[k] = v.mean()
                row[f"{k}_ci"] = 1.96 * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
            out.append(row)
    summary = pd.DataFrame(out)
    summary.to_csv(os.path.join(OUT, "annotator_agreement_summary.csv"), index=False)
    pd.set_option("display.width", 200)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
