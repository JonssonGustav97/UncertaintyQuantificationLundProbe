"""Bootstrap reference: 9 annotators drawn with replacement from the 9, scored
against the real 9 annotators with the methods' metrics.

Per test patient and organ, REPS times: draw 9 of the 9 annotators' masks with
replacement. Their mean map p is taken as the true probabilities, so its
variance map is p(1-p) as for the baseline (no n/(n-1)). p and p(1-p) are scored
against the mean and variance (n/(n-1) t(1-t)) of all 9 annotators with Soft
Dice, CoS and J_w (map_scores, the same whole-volume definitions as for the
methods), and p against the annotators' mean with ECE and ACE
(calibration_scores). The REPS draws are averaged per
patient. GED is that of a consensus mask by leave-one-out (consensus_ged), once
per patient: the consensus of eight annotators against the ninth, for the
prostate the voxels of at least half of them, for the urethra a 6 mm disc per
slice (urethra_discs; the mean >= 0.5 is only a sliver where the annotators'
discs overlap). Only the
30 final test patients (not DEV_PATIENTS); the summary is the mean +- 1.96
standard error over them.

The drawn panel shares annotators with the reference (on average 1 - (8/9)^9 =
65 % of them), so these values are an optimistic, within-panel reference.

Run from the repository root (CPU only):  python -m oracle.bootstrap_panel_vs_full
Writes results/bootstrap_panel_vs_full_{per_case,summary}.csv.
"""
import os

import numpy as np
import pandas as pd
from tqdm import tqdm

from uq import dataloader_crop
from uq.method_io import DEV_PATIENTS, ORGANS, annotator_variance, case_patient_id, root_dir

REPS = 50
SEED = 0
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
KEYS = {"soft_dice": "Soft Dice", "cos": "CoS", "wjac": "J_w", "ece": "ECE", "ace": "ACE"}
SUMMARY_KEYS = {**KEYS, "ged": "GED"}
URETHRA_RADIUS_MM = 3.0


def map_scores(p, t, u, v):
    """Whole-volume scores against the annotators: Soft Dice of the mean map p
    against the annotators' mean t, and on the variance maps u (predicted) and v
    (annotators) the bias (total predicted / total annotator variance), CoS and J_w."""
    p, t = p.astype(np.float64).ravel(), t.astype(np.float64).ravel()
    u, v = u.astype(np.float64).ravel(), v.astype(np.float64).ravel()
    return {"soft_dice": 2 * np.minimum(p, t).sum() / (p.sum() + t.sum()),
            "bias": u.sum() / v.sum(),
            "cos": (u * v).sum() / np.sqrt((u ** 2).sum() * (v ** 2).sum()),
            "wjac": np.minimum(u, v).sum() / np.maximum(u, v).sum()}


def calibration_scores(probs, targets, n_bins=10):
    """ECE and ACE as for the methods (float32, equal-width bins,
    the last one closed; ACE the unweighted mean over the non-empty bins)."""
    p = np.asarray(probs, dtype=np.float32).ravel()
    t = np.asarray(targets, dtype=np.float32).ravel()
    edges = np.linspace(0, 1, n_bins + 1, dtype=np.float32)
    ece, errors = 0.0, []
    for i in range(n_bins):
        upper = (p <= edges[i + 1]) if i == n_bins - 1 else (p < edges[i + 1])
        mask = (p >= edges[i]) & upper
        if mask.any():
            error = abs(float(t[mask].mean()) - float(p[mask].mean()))
            ece += mask.sum() / p.size * error
            errors.append(error)
    return ece, (np.mean(errors) if errors else 0.0)


def urethra_discs(masks, thr=0.5):
    """The urethra consensus for GED: per slice a disc of the annotators' 6 mm
    diameter (EURO-PROBE draws the urethra as a 6 mm disc per slice), centred on
    the slice's voxel of highest annotator mean (of ties, the one nearest their
    centroid), on the slices where at least half of the annotators drew the
    urethra. Voxels whose centre is within 3 mm are inside. Per slice rather than
    one straight cylinder, as the urethra tilts and bends (median 5.4 mm off a
    line along the slices)."""
    t = masks.mean(0)
    sx, sy = dataloader_crop.TARGET_SPACING[:2]
    x, y = np.ogrid[:t.shape[0], :t.shape[1]]
    drawn = (masks >= thr).any(axis=(1, 2)).sum(0) >= len(masks) / 2     # (D,) slices
    out = np.zeros_like(t, dtype=np.float32)
    for s in np.flatnonzero(drawn):
        ts = t[:, :, s]
        ties = np.argwhere(ts >= ts.max() - 1e-6)
        x0, y0 = ties[np.argmin(((ties - ties.mean(0)) ** 2).sum(1))]
        out[:, :, s] = ((x - x0) * sx) ** 2 + ((y - y0) * sy) ** 2 <= URETHRA_RADIUS_MM ** 2
    return out


def consensus_ged(masks, organ, thr=0.5, eps=1e-6):
    """GED of a consensus mask, a model without variability, by leave-one-out:
    the consensus of eight annotators (at least half of them; urethra_discs for
    the urethra) against the ninth, d = 1 - IoU averaged over the nine left-out
    annotators. On the scale of the methods' GED (D^2, d = 1 - IoU, self-pairs left out): 2 E d(c, Y) minus
    the annotators' mean pairwise distance, the samples' term being 0."""
    b = (masks.reshape(len(masks), -1) >= thr).astype(np.float32)

    def dist(x, y):
        inter = x @ y.T
        return 1 - (inter + eps) / (x.sum(1)[:, None] + y.sum(1)[None, :] - inter + eps)

    d_cy = []
    for j in range(len(masks)):
        rest = np.delete(masks, j, axis=0)
        c = urethra_discs(rest) if organ == "urethra" else (rest.mean(0) >= thr).astype(np.float32)
        d_cy.append(dist(c.reshape(1, -1), b[j:j + 1])[0, 0])
    d_yy = dist(b, b)[~np.eye(len(b), dtype=bool)].mean()
    return 2 * np.mean(d_cy) - d_yy


def main():
    ds = dataloader_crop.get_dataloaders(root_dir=os.environ.get("LUNDPROBE_ROOT", root_dir),
                                         batch_size=1, num_workers=0,
                                         dataset_type="extendedPart").dataset
    rng = np.random.default_rng(SEED)
    rows = []
    test = [i for i in range(len(ds.data)) if case_patient_id(ds.data[i]) not in DEV_PATIENTS]
    for idx in tqdm(test, desc="patients"):
        pid = case_patient_id(ds.data[idx])
        item = ds[idx]
        for organ in ORGANS:
            masks = item[organ][:, 0].numpy().astype(np.float32)      # (9, H, W, D)
            n = len(masks)
            t, v = masks.mean(0), annotator_variance(masks)
            reps = []
            for _ in range(REPS):
                p = masks[rng.integers(0, n, n)].mean(0)
                s = map_scores(p, t, p * (1 - p), v)
                s["ece"], s["ace"] = calibration_scores(p, t)
                reps.append([s[k] for k in KEYS])
            ged = consensus_ged(masks, organ)
            rows.append({"patient": pid, "organ": organ,
                         **dict(zip(KEYS, np.nanmean(reps, axis=0))), "ged": ged})
    per_case = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    per_case.to_csv(os.path.join(OUT, "bootstrap_panel_vs_full_per_case.csv"), index=False)

    out = []
    for organ, g in per_case.groupby("organ"):
        row = {"n": len(g), "organ": organ}
        for k in SUMMARY_KEYS:
            x = g[k].dropna().to_numpy()
            row[k] = x.mean()
            row[f"{k}_ci"] = 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
        out.append(row)
    summary = pd.DataFrame(out)
    summary.to_csv(os.path.join(OUT, "bootstrap_panel_vs_full_summary.csv"), index=False)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
