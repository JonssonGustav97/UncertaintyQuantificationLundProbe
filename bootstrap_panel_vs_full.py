"""Bootstrap reference: 9 annotators drawn with replacement from the 9, scored
against the real 9 annotators with the methods' metrics.

Per test patient and organ, REPS times: draw 9 of the 9 annotators' masks with
replacement; their mean map and variance map (method_io.annotator_variance,
n/(n-1) t(1-t), the methods' form) are scored against the mean and variance of
all 9 annotators with Soft Dice, CoS and J_w (plot_slice_strips.map_scores, the
same whole-volume definitions as evaluate_all.py). The REPS draws are averaged
per patient; the summary is the mean +- 1.96 standard error over patients, for
all test patients and for the five development patients.

The drawn panel shares annotators with the reference (on average 1 - (8/9)^9 =
65 % of them), so these values are an optimistic, within-panel reference.

Run from scripts/ (CPU only):  python bootstrap_panel_vs_full.py
Writes results_arrhenius/bootstrap_panel_vs_full_{per_case,summary}.csv.
"""
import os

import numpy as np
import pandas as pd
from tqdm import tqdm

import dataloader_crop
from method_io import DEV_PATIENTS, ORGANS, annotator_variance, case_patient_id, root_dir
from plot_slice_strips import map_scores

REPS = 50
SEED = 0
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_arrhenius")
KEYS = {"soft_dice": "Soft Dice", "cos": "CoS", "wjac": "J_w"}


def main():
    ds = dataloader_crop.get_dataloaders(root_dir=os.environ.get("LUNDPROBE_ROOT", root_dir),
                                         batch_size=1, num_workers=0,
                                         dataset_type="extendedPart").dataset
    rng = np.random.default_rng(SEED)
    rows = []
    for idx in tqdm(range(len(ds.data)), desc="patients"):
        pid = case_patient_id(ds.data[idx])
        item = ds[idx]
        for organ in ORGANS:
            masks = item[organ][:, 0].numpy().astype(np.float32)      # (9, H, W, D)
            n = len(masks)
            t, v = masks.mean(0), annotator_variance(masks)
            reps = []
            for _ in range(REPS):
                panel = masks[rng.integers(0, n, n)]
                s = map_scores(panel.mean(0), t, annotator_variance(panel), v)
                reps.append([s[k] for k in KEYS])
            rows.append({"patient": pid, "organ": organ,
                         **dict(zip(KEYS, np.nanmean(reps, axis=0)))})
    per_case = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    per_case.to_csv(os.path.join(OUT, "bootstrap_panel_vs_full_per_case.csv"), index=False)

    out = []
    for subset, sel in (("all test patients", per_case),
                        ("5 development patients", per_case[per_case.patient.isin(DEV_PATIENTS)])):
        for organ, g in sel.groupby("organ"):
            row = {"patients": subset, "n": len(g), "organ": organ}
            for k in KEYS:
                x = g[k].dropna().to_numpy()
                row[k] = x.mean()
                row[f"{k}_ci"] = 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
            out.append(row)
    summary = pd.DataFrame(out)
    summary.to_csv(os.path.join(OUT, "bootstrap_panel_vs_full_summary.csv"), index=False)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
