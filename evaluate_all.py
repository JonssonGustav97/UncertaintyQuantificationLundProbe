import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import torch
from monai.metrics import HausdorffDistanceMetric, SurfaceDiceMetric
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from tqdm import tqdm

import dataloader_crop
from method_io import (
    METHODS,
    ORGANS,
    case_patient_id,
    load_method_case,
    root_dir,
)
from plot_utils import (
    SLOT_TITLES,
    equivalent_k,
    plot_annotator_curves,
    plot_dice_weight_sweep,
    dice_weight_sweep_values,
    plot_case_results,
    plot_entropy_results,
    plot_global_reliability_grid,
    plot_mean_std_grid_all_methods,
    reference_crop,
)
from plot_slice_strips import annotator_names, plot_patient


parser = argparse.ArgumentParser()
parser.add_argument("--out_root", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                      "results_arrhenius", "eval_all_methods"),
                    help="Output folder. Default: every method together (method_io.DEFAULT_PRED_DIRS), "
                         "so the combined figures hold them all.")
parser.add_argument("--max_cases", type=int, default=None,
                    help="Only evaluate the first N test cases (for a quick check).")
parser.add_argument("--patients", nargs="+", default=None,
                    help="Only these patient ids (folder names, e.g. newAcq_250d6075dd465a1a).")
parser.add_argument("--methods", nargs="+", default=None, choices=list(METHODS),
                    help="Only these methods (default: all in method_io.METHODS).")
parser.add_argument("--curve_reps", type=int, default=10,
                    help="Rater-bootstrap draws per patient and panel size k for the "
                         "annotator-equivalence curves (0 = skip them).")
parser.add_argument("--sweep_root", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                        "results_arrhenius", "unet_dice"),
                    help="Folder with dice<w>/eval/ of each Dice loss weight w. After the "
                         "evaluation, the metrics of every weight evaluated so far are "
                         "plotted against w (dice_weight_sweep.png there). '' = skip.")
cli = parser.parse_args()
if cli.methods:
    METHODS = {m: METHODS[m] for m in cli.methods}

batch_size  = 1
num_workers = 0
threshold   = 0.5
out_root    = cli.out_root

# The crop test set carries no image metadata; its voxel size is fixed.
CROP_SPACING = np.array(dataloader_crop.TARGET_SPACING, dtype=np.float32)

SURFACE_DICE_THRESHOLDS = {"prostate": 1.0, "urethra": 3.0, "rectum": 3.0}   # tolerance in mm

# Every method is also evaluated with the std map taken as the Bernoulli std
# of the mean probability, sqrt(P * (1 - P)), instead of the spread across
# samples. Every other metric is identical to the base method, so a variant
# copies those from its base and only recomputes the std-map metrics.
#
# MCD's spread across samples comes from dropout on the weights: epistemic
# uncertainty, which the observers' t(1 - t) has no counterpart of. Its variant
# keeps only the aleatoric part, by the law of total variance
#   P(1 - P) = mean_s p_s(1 - p_s) + Var_s(p_s),
# i.e. std = sqrt(mean_s p_s(1 - p_s)) = sqrt(P(1 - P) - Var_s(p_s)). The other
# methods' sample spread models the annotators (aleatoric), so they keep P(1 - P).
ALEATORIC_ONLY = {"mcd"}
BERNOULLI_VARIANTS = {m: f"{m}_bernoulli" for m in METHODS}
STD_MAP_KEYS = ("NCC_std", "cosNCC_std", "MAEgt_std", "bias", "upred", "uobs", "wjac_std")

# GED, HM-IoU and MMD compare the samples one by one with the annotators, so they
# are only computed for the methods whose samples are draws of segmentations
# (Baseline, MCD and TTA are not meant to be used as samples), and on the first
# N_SET_SAMPLES samples, as many as there are annotators. Every other metric uses
# all the samples (ProbUNet / PHiSeg / Flow-SSN: 50, see run_pipeline.sh).
SET_METRIC_METHODS = {"condunet", "probunet", "phiseg", "flowssn", "ensemble", "diffusion"}
N_SET_SAMPLES = 9

# Each base method directly followed by its variant, so a case's samples can be
# freed as soon as both are done (50 samples of a 3D volume are large).
EVAL_METHODS = {}
for _base, _variant in BERNOULLI_VARIANTS.items():
    EVAL_METHODS[_base] = METHODS[_base]
    EVAL_METHODS[_variant] = {
        **METHODS[_base],
        "title_prefix": METHODS[_base]["title_prefix"]
                        + ("(aleatoric std) " if _base in ALEATORIC_ONLY else "(Bernoulli std) "),
        "std_mode":     "aleatoric" if _base in ALEATORIC_ONLY else "bernoulli",
        "base":         _base,
    }

# ---------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------

def dice_3d(pred, target, eps=1e-6):
    intersection = (pred * target).sum(dim=(1, 2, 3, 4))
    denom = pred.sum(dim=(1, 2, 3, 4)) + target.sum(dim=(1, 2, 3, 4))
    return (2 * intersection + eps) / (denom + eps)


def compute_hd(pred, gt, spacing):
    metric = HausdorffDistanceMetric(
        include_background=False, percentile=95,
        reduction="mean", distance_metric="euclidean",
    )
    metric(pred, gt, spacing=tuple(spacing.tolist()))
    return metric.aggregate().item()


def compute_surface_dice(pred, gt, thr, spacing):
    """Surface Dice with tolerance `thr` in mm (distances use the voxel size)."""
    metric = SurfaceDiceMetric(
        include_background=False, class_thresholds=[thr], reduction="mean"
    )
    metric(pred, gt, spacing=tuple(float(s) for s in spacing))
    return metric.aggregate().item()


def dice_np(a, b, eps=1e-6):
    return (2 * np.sum(a * b) + eps) / (np.sum(a) + np.sum(b) + eps)


def soft_dice(pred_mean, gt_mean):
    """Soft Dice of the mean probability map against the observers' mean (the
    fraction of observers per voxel), as in DrDryg/lundprobe-uncertainty:
    2 sum min(p, t) / (sum p + sum t). Equals the ordinary Dice for binary maps
    and reaches 1 only when p = t everywhere."""
    p = torch.as_tensor(pred_mean).reshape(-1).double()
    t = torch.as_tensor(gt_mean).reshape(-1).double()
    denom = p.sum() + t.sum()
    return (2 * torch.minimum(p, t).sum() / denom).item() if denom > 0 else float("nan")


def iou_np(a, b, eps=1e-6):
    inter = np.sum(a * b)
    return (inter + eps) / (np.sum(a) + np.sum(b) - inter + eps)


def iou_distance(a, b):
    """1 - IoU, the distance used for GED and Hungarian matching in the literature
    (Kohl et al. 2018/2019, PHiSeg). Two empty masks have distance 0."""
    return 1 - iou_np(a, b)


def rbf_kernel(X, Y, sigma=1.0):
    dists = cdist(X, Y, metric="sqeuclidean")
    return np.exp(-dists / (2 * sigma ** 2))


def calibration_scores(probs, targets, n_bins=10):
    probs   = probs.reshape(-1)
    targets = targets.reshape(-1).float()
    bins    = torch.linspace(0, 1, n_bins + 1, device=probs.device)
    ece = 0.0
    ace = 0.0
    valid_bins = 0
    for i in range(n_bins):
        upper = ((probs <= bins[i + 1]) if i == n_bins - 1
                 else (probs < bins[i + 1]))
        mask  = (probs >= bins[i]) & upper
        if mask.sum() > 0:
            bin_conf  = probs[mask].mean()
            bin_acc   = targets[mask].mean()
            bin_error = torch.abs(bin_acc - bin_conf)
            ece += (mask.sum().float() / probs.numel()) * bin_error
            ace += bin_error
            valid_bins += 1
    if valid_bins > 0:
        ace = ace / valid_bins
    return ece.item(), ace.item()


def reliability_bins_with_spread(prob_list, target_list, n_bins=10,
                                 min_voxels=20, q_lo=10, q_hi=90):
    """Pooled reliability curve plus its spread over patients.

    The point in each bin is the pooled (all voxels, all patients) value. The
    error bar spans the q_lo-q_hi percentiles of the
    per-patient observed frequency in that bin; a patient only counts towards a
    bin when it has at least min_voxels voxels there, so near-empty bins don't
    produce noisy frequencies. Percentile bars need not be centred on the
    pooled point.

    Returns xs, ys, yerr_lo, yerr_hi (yerr_* are distances below/above ys,
    nan where fewer than two patients populate the bin).
    """
    bins  = torch.linspace(0, 1, n_bins + 1)

    def bin_mask(p, i):
        upper = (p <= bins[i + 1]) if i == n_bins - 1 else (p < bins[i + 1])
        return (p >= bins[i]) & upper

    flat_p = [p.reshape(-1).float() for p in prob_list]
    flat_t = [t.reshape(-1).float() for t in target_list]
    all_p  = torch.cat(flat_p)
    all_t  = torch.cat(flat_t)

    xs, ys, err_lo, err_hi = [], [], [], []
    for i in range(n_bins):
        mask = bin_mask(all_p, i)
        if mask.sum() == 0:
            continue
        y = all_t[mask].mean().item()
        xs.append(all_p[mask].mean().item())
        ys.append(y)

        per_patient = []
        for p, t in zip(flat_p, flat_t):
            m = bin_mask(p, i)
            if m.sum() >= min_voxels:
                per_patient.append(t[m].mean().item())
        if len(per_patient) >= 2:
            lo, hi = np.percentile(per_patient, [q_lo, q_hi])
            err_lo.append(max(y - lo, 0.0))
            err_hi.append(max(hi - y, 0.0))
        else:
            err_lo.append(np.nan)
            err_hi.append(np.nan)
    return xs, ys, err_lo, err_hi


def ncc_3d(pred, target, eps=1e-8):
    pred   = pred.reshape(-1).float()
    target = target.reshape(-1).float()
    pred   = pred - pred.mean()
    target = target - target.mean()
    num    = torch.sum(pred * target)
    denom  = torch.sqrt(torch.sum(pred ** 2) * torch.sum(target ** 2) + eps)
    return (num / denom).item()


PROB_LO, PROB_HI = 0.01, 0.99   # a voxel counts as uncertain when its mean
                                # probability lies strictly inside this band


def std_map_metrics(pred_std, gt_std, pred_mean, gt_mean,
                    lo=PROB_LO, hi=PROB_HI, eps=1e-8):
    """Agreement between the predicted and the inter-observer std maps, measured
    over the voxels that are genuinely uncertain.

    A voxel counts as uncertain when its *mean* map lies strictly inside
    (lo, hi) - the label there is neither confidently background nor
    confidently foreground. The metrics run on the union of the model's
    uncertain voxels and the observers', so uncertainty placed where the
    observers were unanimous is penalised just as missing uncertainty is.
    The exceptions are cos, bias and wjac, which run over the whole volume and
    so are unaffected by either mask; see below.

    With N binary observers, gt_mean in (lo, hi) means at least one but not all
    of them included the voxel, so the GT side of the mask is the same set as
    "the observers disagreed". The model side is what this definition changes:
    it now covers every voxel the model is unsure about, whether that shows up
    as spread across samples or as a soft mean probability.

    Returns a dict with:
      ncc     Pearson correlation of the two std maps over the union mask.
              Scale-invariant, so it scores *where* the uncertainty sits, not
              how large it is. Mean-centred, so it can go negative when the two
              maps barely overlap.
      cos     cosine similarity (uncentred correlation) of the two VARIANCE maps
              (std^2, as wjac) over the whole volume, no mask:
              sum(u_pred u_gt) / sqrt(sum u_pred^2 sum u_gt^2). Variance maps
              are non-negative with a meaningful zero; voxels where both are 0
              add nothing, and uncertainty the model puts where the annotators
              agreed only adds to the denominator. Bounded [0, 1]: 1 =
              proportional maps, 0 = disjoint. Scale-invariant: placement only.
              (Until 2026-10-19 on the std maps over DrDryg's region B, the
              annotator-disagreement voxels dilated by one.)
      mae_gt  sum |pred_std - gt_std| over the union, divided by the number of
              GT-uncertain voxels. The denominator does not depend on the model,
              so uncertainty invented where the observers agreed is penalised
              rather than averaged away. An error density, not bounded by 1.
      bias    uncertainty bias as in DrDryg/lundprobe-uncertainty: total
              predicted VARIANCE over the whole volume divided by total observer
              variance, sum(pred_std^2) / sum(gt_std^2), i.e. sum p(1-p) /
              sum t(1-t) for a Bernoulli std map (for a sample std map the
              between-sample variance). Does the model produce the right *amount*
              of uncertainty? 1.0 is correct, below 1 too little, above 1 too
              much. On the variance rather than the std: a tiny probability p
              adds ~p here but ~sqrt(p) to a std sum, so a diffuse probability
              floor no longer dominates. gt_std is 0 wherever the observers
              agreed, so this needs no mask and does not depend on lo/hi.
              It scores amount only, not placement: read it next to wjac/cos.
              upred / uobs are the two totals, for a pooled bias over patients
              (sum of upred / sum of uobs), which is how that repository reports
              a split.
      wjac    weighted Jaccard (Ruzicka) similarity of the two VARIANCE maps
              (std^2: p(1-p) and t(1-t) for Bernoulli maps) over the whole
              volume, as in DrDryg/lundprobe-uncertainty:
              sum min(u_gt, u_pred) / sum max(u_gt, u_pred). Needs no mask:
              voxels where both are 0 add nothing; a faint probability p adds
              only ~p (on the std it would add ~sqrt(p) and a diffuse floor
              would dominate). Bounded [0, 1], 1 = identical maps. Unlike
              ncc/cos it is NOT scale-invariant, so it answers placement and
              magnitude together.

    All are nan if the observers agree everywhere for this organ/case; ncc is
    additionally nan if either map is constant on the union.
    """
    def flat(a):
        return torch.as_tensor(a).detach().reshape(-1).float()   # stays on its device
    pred, gt = flat(pred_std), flat(gt_std)
    pm, gm   = flat(pred_mean), flat(gt_mean)
    gunc  = (gm > lo) & (gm < hi)
    mask  = gunc | ((pm > lo) & (pm < hi))
    n     = int(mask.sum())
    n_gt  = int(gunc.sum())
    if n == 0 or n_gt == 0:
        return {"ncc": float("nan"), "cos": float("nan"),
                "mae_gt": float("nan"), "bias": float("nan"),
                "upred": float("nan"), "uobs": float("nan"),
                "wjac": float("nan")}
    upred  = float((pred.double() ** 2).sum())        # sum of variances, whole volume
    uobs   = float((gt.double() ** 2).sum())
    bias   = upred / uobs if uobs > 0 else float("nan")
    # wjac over the whole volume, no mask, on the VARIANCE maps (std^2, i.e.
    # p(1-p) and t(1-t) for Bernoulli maps), as DrDryg's wJaccard: a faint
    # probability p adds ~p there instead of ~sqrt(p), so a diffuse
    # low-probability floor does not dominate. Voxels where both are 0 add nothing.
    pvar, gvar = pred.double() ** 2, gt.double() ** 2
    sum_max = torch.maximum(pvar, gvar).sum()
    wjac    = ((torch.minimum(pvar, gvar).sum() / sum_max).item()
               if float(sum_max) > 0 else float("nan"))
    # cos over the whole volume, no mask, on the same VARIANCE maps as wjac.
    # Voxels where both are 0 add nothing; uncertainty the model puts where the
    # annotators agreed only adds to the denominator.
    denom  = torch.sqrt((pvar ** 2).sum() * (gvar ** 2).sum())
    cos    = (torch.sum(pvar * gvar) / denom).item() if float(denom) > 0 else float("nan")
    pred   = pred[mask]
    gt     = gt[mask]
    mae_gt = (pred - gt).abs().sum().item() / n_gt
    if n < 2 or pred.var() < 1e-20 or gt.var() < 1e-20:
        ncc = float("nan")
    else:
        pc    = pred - pred.mean()
        gc    = gt - gt.mean()
        denom = torch.sqrt(torch.sum(pc ** 2) * torch.sum(gc ** 2) + eps)
        ncc   = (torch.sum(pc * gc) / denom).item()
    return {"ncc": ncc, "cos": cos, "mae_gt": mae_gt, "bias": bias,
            "upred": upred, "uobs": uobs, "wjac": wjac}


def generalized_energy_distance(preds, gts):
    """D^2_GED with d = 1 - IoU (Kohl et al. 2018), no square root. Self-pairs are
    left out of the within-set terms (unbiased estimate)."""
    d_sy     = np.mean([iou_distance(p, g) for p in preds for g in gts])
    pairs_ss = [iou_distance(preds[i], preds[j])
                for i in range(len(preds)) for j in range(len(preds)) if i != j]
    d_ss     = np.mean(pairs_ss) if pairs_ss else 0.0
    pairs_yy = [iou_distance(gts[i], gts[j])
                for i in range(len(gts)) for j in range(len(gts)) if i != j]
    d_yy     = np.mean(pairs_yy) if pairs_yy else 0.0
    return 2 * d_sy - d_ss - d_yy


def hungarian_matching(preds, gts):
    """Hungarian-matched IoU (HM-IoU, Kohl et al. 2019): mean IoU of the optimal
    one-to-one pairing of samples and observers. Higher is better."""
    cost = np.array([[iou_distance(p, g) for g in gts] for p in preds])
    row_ind, col_ind = linear_sum_assignment(cost)
    return 1 - cost[row_ind, col_ind].mean()


def maximum_mean_discrepancy(X, Y):
    X_flat = np.array([x.flatten() for x in X])
    Y_flat = np.array([y.flatten() for y in Y])
    n, m   = X_flat.shape[0], Y_flat.shape[0]
    dists  = cdist(X_flat, Y_flat, "sqeuclidean")
    sigma  = np.median(dists) if np.median(dists) > 0 else 1.0
    Kxx    = rbf_kernel(X_flat, X_flat, sigma)
    Kyy    = rbf_kernel(Y_flat, Y_flat, sigma)
    Kxy    = rbf_kernel(X_flat, Y_flat, sigma)
    return (
        (Kxx.sum() - np.trace(Kxx)) / max(n * (n - 1), 1)
        + (Kyy.sum() - np.trace(Kyy)) / max(m * (m - 1), 1)
        - 2 * Kxy.mean()
    )


def entropy_map(prob_map, eps=1e-8):
    if prob_map.dim() == 4:
        prob_map = prob_map.squeeze(0)
    return -(
        prob_map * torch.log(prob_map + eps)
        + (1 - prob_map) * torch.log(1 - prob_map + eps)
    )


# ---------------------------------------------------------------
# Annotator-equivalence curves (rater bootstrap)
# ---------------------------------------------------------------
# The noise ceiling of DrDryg/lundprobe-uncertainty (src/lpu/metrics/ceiling.py)
# with the panel size as a free variable. For each patient, organ and k, two
# panels are drawn independently with replacement from the patient's N observers:
#   - a k-observer panel that plays the method: mean map p = mean of its k masks,
#     std map sqrt(p(1-p)), the Bernoulli std the methods are evaluated with;
#   - an N-observer reference panel that plays the observer mean.
# The panel is scored against the reference with the same metric functions as the
# methods. Independent panels give it the same handicap as a method - scored
# against one noisy N-observer panel, not the truth - where a k-subset of the full
# panel would partly score against itself. At k = N this is DrDryg's panel-vs-panel
# ceiling. k runs from 1 to N, the annotators there are. A method's "equivalent k"
# is where its value crosses the curve: how many
# annotators' worth of agreement (or of uncertainty, for the std-map metrics) it
# reproduces.

CURVE_METRICS = [   # (csv key, display name, better), in panel order
    ("soft_dice",   "Soft Dice",    "higher"),
    ("cosNCC_std",  "CoS",          "higher"),
    ("wjac_std",    "$J_w$",        "higher"),
]
CURVE_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
curve_rng    = np.random.default_rng(0)


def panel_scores(p_masks, ref_masks):
    """A k-observer panel (k, H, W, D) scored against an N-observer reference
    panel (N, H, W, D), observer masks as voxel fractions, the way the methods
    are scored: the panel's mean map p and Bernoulli std sqrt(p(1-p)) against the
    reference mean (calibration, soft Dice, std-map metrics)."""
    p_mean, ref_mean = p_masks.mean(0), ref_masks.mean(0)
    p_std   = torch.sqrt((p_mean * (1 - p_mean)).clamp(min=0))
    ref_std = torch.sqrt((ref_mean * (1 - ref_mean)).clamp(min=0))
    sm = std_map_metrics(p_std, ref_std, p_mean, ref_mean)
    ece, ace = calibration_scores(p_mean, ref_mean)
    return {"NCC_std": sm["ncc"], "cosNCC_std": sm["cos"], "MAEgt_std": sm["mae_gt"],
            "wjac_std": sm["wjac"], "upred": sm["upred"], "uobs": sm["uobs"],
            "ece": ece, "ace": ace, "soft_dice": soft_dice(p_mean, ref_mean)}


@torch.no_grad()
def annotator_case_curve(obs, reps, rng):
    """obs: (N, H, W, D) observer masks (voxel fractions). Returns {k: {key: mean over
    reps}} for k = 1..N, or None for N < 2 (both panels would be the one observer)."""
    n = obs.shape[0]
    if n < 2:
        return None
    obs = obs.to(CURVE_DEVICE).float()
    out = {}
    for k in range(1, n + 1):
        acc = {}
        for _ in range(reps):
            a = rng.integers(0, n, k)
            b = rng.integers(0, n, n)
            row = panel_scores(obs[torch.as_tensor(a, device=CURVE_DEVICE)],
                               obs[torch.as_tensor(b, device=CURVE_DEVICE)])
            for key, v in row.items():
                acc.setdefault(key, []).append(float(v))
        out[k] = {key: (np.nanmean(v) if not np.all(np.isnan(v)) else np.nan)
                  for key, v in acc.items()}
    return out


def _patient_aggregate(per_case, key, w):
    """Aggregate per-case values with patient weights w (draws, n_cases) as the
    summary does: nan-aware mean, or pooled upred / uobs for bias_pooled."""
    if key == "bias_pooled":
        up = np.array([c["upred"] for c in per_case])
        uo = np.array([c["uobs"] for c in per_case])
        ok = ~(np.isnan(up) | np.isnan(uo))
        with np.errstate(invalid="ignore", divide="ignore"):
            return (w[:, ok] @ up[ok]) / (w[:, ok] @ uo[ok])
    v   = np.array([c.get(key, np.nan) for c in per_case], dtype=float)
    ok  = ~np.isnan(v)
    tot = w[:, ok].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(tot > 0, (w[:, ok] @ v[ok]) / tot, np.nan)


def aggregate_curves(case_curves, se_draws=1000, seed=0):
    """{key: (ks, value, patient-bootstrap SE)} over patients. The value at k uses
    the patients evaluated at k (k <= N of that patient)."""
    ks  = sorted({k for c in case_curves for k in c})
    rng = np.random.default_rng(seed)
    curves = {}
    for key, _, _ in CURVE_METRICS:
        vals, ses = [], []
        for k in ks:
            per_case = [c[k] for c in case_curves if k in c]
            n = len(per_case)
            vals.append(_patient_aggregate(per_case, key, np.ones((1, n)))[0])
            draws = _patient_aggregate(per_case, key,
                                       rng.multinomial(n, np.full(n, 1.0 / n), size=se_draws))
            ses.append(np.nanstd(draws, ddof=1))
        curves[key] = (np.array(ks), np.array(vals), np.array(ses))
    return curves


CSV_FIELDS = ["case"]
for _o in ORGANS:
    CSV_FIELDS += [
        f"dice_{_o}", f"hd_{_o}", f"surface_dice_{_o}",
        f"ece_{_o}", f"ace_{_o}", f"NCC_{_o}",
        f"soft_dice_{_o}",
        f"NCC_std_{_o}", f"cosNCC_std_{_o}", f"MAEgt_std_{_o}", f"bias_{_o}", f"wjac_std_{_o}",
        f"upred_{_o}", f"uobs_{_o}",
        f"ged_{_o}", f"mmd_{_o}", f"hm_{_o}",
    ]


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------
test_loader = dataloader_crop.get_dataloaders(
    root_dir=os.environ.get("LUNDPROBE_ROOT", root_dir),
    batch_size=batch_size,
    num_workers=num_workers,
    dataset_type="extendedPart",
)

# Ordered patient ids — the loader (shuffle=False) yields samples in the same
# order as its underlying data list, so global sample index -> patient_id.
# Diffusion samples are matched to GT by this id.
patient_ids = [case_patient_id(s) for s in test_loader.dataset.data]

# Per-method accumulators
method_results  = {m: []                          for m in EVAL_METHODS}
method_probs    = {m: {o: [] for o in ORGANS}     for m in EVAL_METHODS}
method_targets  = {m: {o: [] for o in ORGANS}     for m in EVAL_METHODS}
annotator_curves_cases = {o: [] for o in ORGANS}   # per patient: {k: {metric: value}}
n_observers            = {o: [] for o in ORGANS}

n_eval_cases = len(test_loader) if cli.max_cases is None else min(cli.max_cases, len(test_loader))
# Only the selected test cases are loaded (each is an image plus 27 observer
# masks); case_idx stays the index in the full test set.
eval_indices = [i for i in range(n_eval_cases)
                if not cli.patients or patient_ids[i] in cli.patients]
if not cli.patients:
    # Without --patients: the cases at least one method has predictions for, so
    # the annotator curves and case counts cover the same patients as the methods.
    eval_indices = [i for i in eval_indices
                    if any(os.path.exists(os.path.join(cfg["pred_dir"], f"case_{i}_b0.npz"))
                           for cfg in METHODS.values() if "pred_dir" in cfg)]
print(f"Test cases evaluated: {len(eval_indices)}")
eval_loader = torch.utils.data.DataLoader(
    torch.utils.data.Subset(test_loader.dataset, eval_indices),
    batch_size=batch_size, shuffle=False, num_workers=num_workers)

for case_idx, batch_data in zip(eval_indices, tqdm(eval_loader, desc="Evaluating")):
    images = batch_data["image"]
    B      = images.shape[0]
    spacing = CROP_SPACING

    gt_raw = {
        "prostate": batch_data["prostate"],
        "urethra":  batch_data["urethra"],
        "rectum":   batch_data["rectum"],
    }
    # The prostate is the whole prostate (urethra included), as the per-organ
    # networks are trained. Observer masks are voxel fractions (dataloader_crop):
    # the observer target t is their mean, a voxel belongs to an observer's
    # segmentation when at least half of it does.
    gt_mean = {o: gt_raw[o].mean(dim=1) for o in ORGANS}
    gt_bin  = {o: (gt_mean[o] >= threshold).float() for o in ORGANS}

    for b in range(B):
        case_name  = f"case_{case_idx}_b{b}"
        patient_id = patient_ids[case_idx * batch_size + b]
        img_np     = images[b, 0].numpy()

        # Per observer: the fractional mask (plots, MMD) and the binary
        # segmentation (>= half the voxel) for GED and Hungarian matching.
        gt_obs = {o: [gt_raw[o][b, g, 0].numpy() for g in range(gt_raw[o].shape[1])]
                  for o in ORGANS}
        gt_obs_bin = {o: [(m >= threshold).astype(np.float32) for m in gt_obs[o]] for o in ORGANS}

        gt_mean_np = {}
        gt_std_np  = {}
        # Observer std map = sqrt(t (1 - t)) of the observer mean t, the same
        # Bernoulli form as the methods' std and DrDryg's t(1 - t). For binary
        # observers it equals their population std; with fractional masks it
        # also counts partial-volume voxels.
        for organ in ORGANS:
            gt_mean_np[organ] = gt_mean[organ][b, 0].numpy()
            t = gt_mean_np[organ]
            gt_std_np[organ] = np.sqrt(np.clip(t * (1 - t), 0, None))

            if cli.curve_reps > 0:
                curve = annotator_case_curve(gt_raw[organ][b, :, 0], cli.curve_reps, curve_rng)
                if curve is not None:
                    annotator_curves_cases[organ].append(curve)
                    n_observers[organ].append(gt_raw[organ].shape[1])

        case_gt_organ_data = {
            o: {"mean_np": gt_mean_np[o], "std_np": gt_std_np[o]} for o in ORGANS
        }

        case_shown_samples   = {}  # method -> {organ: first N_SET_SAMPLES samples}, sample strips
        case_method_mean_std = {}
        case_bernoulli_mean_std = {}
        loaded_cases = {}
        case_rows    = {}      # base method -> this case's row, reused by its variant

        for method_name, cfg in EVAL_METHODS.items():
            base_name = cfg.get("base", method_name)
            if base_name not in loaded_cases:
                loaded_cases[base_name] = load_method_case(cfg, case_name, patient_id)
            case_samples = loaded_cases[base_name]
            if case_samples is None:
                continue
            is_variant = "base" in cfg

            row = {"case": case_name}
            out_dir      = os.path.join(out_root, method_name)
            title_prefix = cfg["title_prefix"]

            organ_shown_samples = {}
            organ_mean_std      = {}

            for organ in ORGANS:
                if organ not in case_samples:                 # method without this organ's network
                    continue
                samples_np = case_samples[organ]              # (N, H, W, D)
                samples_t  = torch.from_numpy(samples_np)     # (N, H, W, D)
                pred_mean_b = samples_t.mean(dim=0).unsqueeze(0).unsqueeze(0).float()  # (1,1,H,W,D)
                if cfg.get("std_mode") == "bernoulli":
                    p = pred_mean_b[0, 0]
                    pred_std_b = torch.sqrt((p * (1 - p)).clamp(min=0)).numpy()  # (H, W, D)
                elif cfg.get("std_mode") == "aleatoric":
                    # mean_s p_s(1 - p_s) = P(1 - P) - Var_s(p_s): between-sample variance removed
                    s = samples_t.float()
                    pred_std_b = torch.sqrt((s * (1 - s)).mean(dim=0).clamp(min=0)).numpy()
                else:
                    pred_std_b = samples_t.std(dim=0, unbiased=False).numpy()  # (H, W, D)
                pred_bin_b  = (pred_mean_b >= threshold).float()

                gt_mean_b = gt_mean[organ][b:b+1]             # (1,1,H,W,D)
                gt_bin_b  = gt_bin[organ][b:b+1]

                if is_variant and base_name in case_rows:
                    # Same samples and mean as the base: only the std map differs.
                    for key, val in case_rows[base_name].items():
                        if key.endswith(f"_{organ}") and not key.startswith(STD_MAP_KEYS):
                            row[key] = val
                else:
                    row[f"dice_{organ}"]         = dice_3d(pred_bin_b, gt_bin_b).item()
                    row[f"hd_{organ}"]           = compute_hd(pred_bin_b, gt_bin_b, spacing)
                    row[f"surface_dice_{organ}"] = compute_surface_dice(
                        pred_bin_b, gt_bin_b, SURFACE_DICE_THRESHOLDS[organ], spacing
                    )
                    ece, ace = calibration_scores(pred_mean_b.squeeze(), gt_mean_b.squeeze())
                    row[f"ece_{organ}"] = f"{ece:.12f}"
                    row[f"ace_{organ}"] = f"{ace:.12f}"
                    row[f"NCC_{organ}"] = ncc_3d(pred_mean_b, gt_mean_b)
                    row[f"soft_dice_{organ}"] = soft_dice(pred_mean_b, gt_mean_b)
                    if base_name in SET_METRIC_METHODS:
                        # GED / HM compare segmentations: the first N_SET_SAMPLES
                        # samples and the observers, binarised at 0.5.
                        pred_samples = list(samples_np[:N_SET_SAMPLES])
                        pred_samples_bin = [(s >= threshold).astype(np.float32) for s in pred_samples]
                        row[f"ged_{organ}"] = generalized_energy_distance(pred_samples_bin, gt_obs_bin[organ])
                        row[f"mmd_{organ}"] = maximum_mean_discrepancy(pred_samples, gt_obs[organ])
                        row[f"hm_{organ}"]  = hungarian_matching(pred_samples_bin, gt_obs_bin[organ])
                sm = std_map_metrics(pred_std_b, gt_std_np[organ],
                                       pred_mean_b, gt_mean_b)
                row[f"NCC_std_{organ}"]     = sm["ncc"]
                row[f"cosNCC_std_{organ}"]   = sm["cos"]
                row[f"MAEgt_std_{organ}"]   = sm["mae_gt"]
                row[f"bias_{organ}"]         = sm["bias"]
                row[f"upred_{organ}"]        = sm["upred"]
                row[f"uobs_{organ}"]         = sm["uobs"]
                row[f"wjac_std_{organ}"]      = sm["wjac"]

                mean_np = pred_mean_b[0, 0].numpy()
                z_ref, crop_ref = reference_crop(gt_mean_np[organ])

                # Segmentation and entropy plots only depend on the mean, so
                # they would be identical for the Bernoulli variants.
                if not is_variant:
                    plot_case_results(
                        img_np, gt_bin_b[0, 0].numpy(), pred_bin_b[0, 0].numpy(),
                        organ, case_name, os.path.join(out_dir, "plots"),
                        z=z_ref, crop=crop_ref,
                    )
                    plot_entropy_results(
                        img_np,
                        entropy_map(pred_mean_b[0, 0]).numpy() / np.log(2),
                        entropy_map(gt_mean_b[0, 0]).numpy() / np.log(2),
                        case_name, organ, os.path.join(out_dir, "entropy_plots"),
                        title_prefix=title_prefix, z=z_ref, crop=crop_ref,
                    )

                if not is_variant and base_name in SET_METRIC_METHODS:
                    organ_shown_samples[organ] = samples_np[:N_SET_SAMPLES].copy()
                organ_mean_std[organ] = {"mean_np": mean_np, "std_np": pred_std_b}

                # A variant's mean map is its base's, so its reliability curve
                # would be identical; skip it (these lists hold full volumes).
                if not is_variant:
                    method_probs[method_name][organ].append(pred_mean_b.cpu())
                    method_targets[method_name][organ].append(gt_mean_b.cpu())

            # Variants are kept out of the main combined figures: the mean/std
            # grid shares one std colour scale across every panel it gets.
            # They get their own grid, drawn in the base method's slot.
            if is_variant:
                case_bernoulli_mean_std[cfg["base"]] = organ_mean_std
                loaded_cases[base_name] = None        # base and variant done: free the samples
            else:
                if organ_shown_samples:
                    case_shown_samples[method_name] = organ_shown_samples
                case_method_mean_std[method_name] = organ_mean_std
                case_rows[method_name]            = row
            method_results[method_name].append(row)

        if case_method_mean_std:
            # Slice strips (variance and mean probability on 5 slices, every
            # method) and sample strips (the sample-based methods' first 9 samples).
            plot_patient(
                img_np, {o: gt_raw[o][b, :, 0].numpy() for o in ORGANS},
                {m: {o: d["mean_np"] for o, d in v.items()} for m, v in case_method_mean_std.items()},
                case_shown_samples, case_name, patient_id, out_root,
                annotators={o: annotator_names(test_loader.dataset.data[case_idx][o], o) for o in ORGANS},
            )
            plot_mean_std_grid_all_methods(
                {"gt": case_gt_organ_data, **case_method_mean_std}, case_name,
                os.path.join(out_root, "combined_mean_std"),
            )
        if case_bernoulli_mean_std:
            plot_mean_std_grid_all_methods(
                {"gt": case_gt_organ_data, **case_bernoulli_mean_std}, case_name,
                os.path.join(out_root, "combined_mean_std_bernoulli"),
            )

# ---------------------------------------------------------------
# Save CSVs + reliability diagrams
# ---------------------------------------------------------------
method_reliability_stats = {}

for method_name, cfg in EVAL_METHODS.items():
    results = method_results[method_name]
    if not results:
        print(f"[{method_name}] No results — skipping (no prediction files found?)")
        continue

    out_dir = os.path.join(out_root, method_name)
    os.makedirs(out_dir, exist_ok=True)

    csv_path = os.path.join(out_dir, "eval_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)

    stats_dict = {}
    for organ in ORGANS:
        ps = method_probs[method_name][organ]
        ts = method_targets[method_name][organ]
        if ps:
            stats_dict[organ] = reliability_bins_with_spread(ps, ts)
    if stats_dict:
        method_reliability_stats[method_name] = stats_dict

    print(f"\n[{method_name}] Cases: {len(results)}")
    for organ in ORGANS:
        vals = [r[f"dice_{organ}"] for r in results if f"dice_{organ}" in r]
        if vals:
            print(f"  Dice {organ:10s}: {np.mean(vals):.4f} ± {np.std(vals):.4f}")
    print(f"  Saved to {csv_path}")

plot_global_reliability_grid(
    method_reliability_stats,
    os.path.join(out_root, "global_reliability_grid.png"),
    # ACE per organ, mean over the patients (as in the tables)
    method_ace={m: {o: float(np.nanmean([float(r[f"ace_{o}"]) for r in method_results[m]
                                          if f"ace_{o}" in r] or [np.nan]))
                    for o in ORGANS}
                for m in method_reliability_stats},
)

# ---------------------------------------------------------------
# One summary spreadsheet: every metric for every method, aggregated over
# cases, with the std-map metrics both from the sample std and from the
# Bernoulli std of the mean map.
# ---------------------------------------------------------------
METRIC_INFO = [   # (csv key, display name, better, std-map metric?)
    ("dice",         "Dice (mean map >= 0.5)",               "higher", False),
    ("hd",           "HD95 [mm]",                            "lower",  False),
    ("surface_dice", "Surface Dice (tol. " + "/".join(f"{SURFACE_DICE_THRESHOLDS[o]:g}" for o in ORGANS)
                     + " mm " + "/".join(o[0].upper() for o in ORGANS) + ")", "higher", False),
    ("ece",          "ECE",                                  "lower",  False),
    ("ace",          "ACE",                                  "lower",  False),
    ("NCC",          "NCC (mean map vs observer mean)",      "higher", False),
    ("soft_dice",    "Soft Dice (vs observer mean)",         "higher", False),
    ("ged",          "GED (D^2, 1 - IoU)",                   "lower",  False),
    ("hm",           "Hungarian-matched IoU",                "higher", False),
    ("mmd",          "MMD",                                  "lower",  False),
    ("NCC_std",      "NCC of std maps",                      "higher", True),
    ("cosNCC_std",   "Cosine similarity of variance maps",        "higher", True),
    ("wjac_std",     "Weighted Jaccard of variance maps (whole volume)", "higher", True),
    ("MAEgt_std",    "MAE of std maps (per GT-uncertain voxel)", "lower", True),
    # Two aggregations of the same per-case bias (sum of variances, see std_map_metrics).
    ("bias_pooled",  "Bias, pooled (variance ratio; 1 = right amount)", "closest to 1", True),
    ("bias",         "Bias, mean over patients",                             "closest to 1", True),
]


def _case_values(method, key):
    return np.array([float(r[key]) for r in method_results[method] if key in r], dtype=float)


summary_rows = {"Mean over cases (bias: pooled / mean)": [], "SD over cases": []}
base_methods = [m for m in METHODS if method_results[m]]
for organ in ORGANS:
    for key, name, better, is_std in METRIC_INFO:
        for std_kind in (("Sample std", "Bernoulli std") if is_std else ("-",)):
            agg = {"Organ": organ.capitalize(), "Metric": name,
                   "Std map from": std_kind, "Better": better}
            sd = dict(agg)
            for m in base_methods:
                src = BERNOULLI_VARIANTS[m] if std_kind == "Bernoulli std" else m
                title = SLOT_TITLES.get(m, m)
                if key == "bias_pooled":
                    # Total predicted over total observer variance across all patients.
                    up = _case_values(src, f"upred_{organ}")
                    uo = _case_values(src, f"uobs_{organ}")
                    ok = ~(np.isnan(up) | np.isnan(uo))
                    agg[title] = up[ok].sum() / uo[ok].sum() if ok.any() and uo[ok].sum() > 0 else np.nan
                    sd[title]  = np.nan
                    continue
                v = _case_values(src, f"{key}_{organ}")
                if v.size == 0 or np.all(np.isnan(v)):
                    agg[title] = sd[title] = np.nan
                    continue
                agg[title] = np.nanmean(v)
                sd[title]  = np.nanstd(v)
            summary_rows["Mean over cases (bias: pooled / mean)"].append(agg)
            summary_rows["SD over cases"].append(sd)

xlsx_path = os.path.join(out_root, "summary_all_methods.xlsx")
n_cases_done = max((len(method_results[m]) for m in base_methods), default=0)
notes = pd.DataFrame({"Note": [
    f"Test cases: {n_cases_done} (crop geometry, dataloader_crop). Methods: "
    + ", ".join(SLOT_TITLES.get(m, m) for m in base_methods) + ".",
    "Prostate = the whole prostate (urethra included). Observer masks are voxel fractions "
    "(exact area resampling to 1 x 1 x 2.5 mm); t = their mean, and an observer's "
    "segmentation for Dice / GED / HM is the voxels at least half inside the contour. "
    "Observer std map = sqrt(t(1-t)).",
    "Values are aggregated over cases: mean, except the uncertainty bias, given pooled "
    "(sum of predicted variance over all patients / sum of observer variance, as in "
    "DrDryg/lundprobe-uncertainty) and as the mean over patients.",
    "GED = D^2_GED with d = 1 - IoU (self-pairs left out, no square root); HM = "
    f"Hungarian-matched IoU between the first {N_SET_SAMPLES} samples and the observers (higher "
    "is better). GED, HM and MMD only for the sample-based methods ("
    + ", ".join(SLOT_TITLES.get(m, m) for m in METHODS if m in SET_METRIC_METHODS)
    + "); every other metric uses all of a method's samples.",
    "Uncertainty bias = sum p(1-p) / sum t(1-t) over the whole volume (for the sample-std "
    "rows: the between-sample variance in place of p(1-p)); 1 = the right amount. It replaces "
    "the earlier std ratio, which summed std maps and was dominated by tiny probabilities.",
    "Soft Dice = 2 sum min(p, t) / (sum p + sum t), with t the observers' mean (fraction of "
    "observers per voxel).",
    "'Std map from = Sample std': std over each method's samples. 'Bernoulli std': "
    "sqrt(P(1-P)) of the mean map P, the same formula as the observer std map. "
    "Only the std-map metrics depend on this; all other metrics have one value per method.",
    "Exception, MCD: its 'Bernoulli std' row is the aleatoric part only, "
    "sqrt(mean_s p_s(1-p_s)) = sqrt(P(1-P) - Var_s(p_s)): the between-sample (dropout, "
    "epistemic) variance is removed, as the observers' t(1-t) has no epistemic part. "
    "The other methods' sample spread models the annotators, so they keep P(1-P).",
    "Per-case values: <method>/eval_results.csv (sample std) and "
    "<method>_bernoulli/eval_results.csv (Bernoulli std).",
]})
with pd.ExcelWriter(xlsx_path, engine="openpyxl") as xw:
    for sheet, rows_ in summary_rows.items():
        sheet_name = "Mean" if sheet.startswith("Mean") else "SD over cases"
        df = pd.DataFrame(rows_)
        df.to_excel(xw, sheet_name=sheet_name, index=False)
        ws = xw.sheets[sheet_name]
        ws.freeze_panes = "E2"
        for col_cells in ws.columns:
            width = max(len(str(c.value)) if c.value is not None else 0 for c in col_cells)
            ws.column_dimensions[col_cells[0].column_letter].width = min(max(10, width + 2), 45)
        for row_cells in ws.iter_rows(min_row=2, min_col=5):
            for c in row_cells:
                # Tiny metrics (ECE, MMD) would print as 0.0000 otherwise.
                small = isinstance(c.value, float) and 0 < abs(c.value) < 1e-3
                c.number_format = "0.00E+00" if small else "0.0000"
    notes.to_excel(xw, sheet_name="Notes", index=False)
    xw.sheets["Notes"].column_dimensions["A"].width = 120
print(f"\nSummary spreadsheet: {xlsx_path}")

# ---------------------------------------------------------------
# Annotator-equivalence curves: per organ, the rater-bootstrap curve over the
# panel size k with a horizontal line per method at its value. The methods'
# values are aggregated as in the summary (mean over cases, bias pooled), from the
# Bernoulli std map sqrt(P(1-P)) (the _bernoulli variants), the same form as the
# panel's std map; for MCD its aleatoric part (see ALEATORIC_ONLY).
# ---------------------------------------------------------------
if cli.curve_reps > 0:
    curve_rows, eq_rows = [], []
    plot_curves, plot_values, plot_n_obs = {}, {}, []
    for organ in ORGANS:
        if not annotator_curves_cases[organ]:
            continue
        curves = aggregate_curves(annotator_curves_cases[organ])
        method_values = {}
        for m in base_methods:
            src  = BERNOULLI_VARIANTS[m]   # std map sqrt(P(1-P)), as the panel's
            vals = {}
            for key, _, _ in CURVE_METRICS:
                if key == "bias_pooled":
                    up = _case_values(src, f"upred_{organ}")
                    uo = _case_values(src, f"uobs_{organ}")
                    ok = ~(np.isnan(up) | np.isnan(uo))
                    vals[key] = up[ok].sum() / uo[ok].sum() if ok.any() and uo[ok].sum() > 0 else np.nan
                else:
                    v = _case_values(src, f"{key}_{organ}")
                    vals[key] = np.nanmean(v) if v.size and not np.all(np.isnan(v)) else np.nan
            method_values[m] = vals
        plot_curves[organ], plot_values[organ] = curves, method_values
        plot_n_obs += n_observers[organ]

        for key, (ks, val, se) in curves.items():
            curve_rows += [{"organ": organ, "metric": key, "k": int(k), "value": v, "se": s}
                           for k, v, s in zip(ks, val, se)]
            for m, vals in method_values.items():
                k_eq, flag = equivalent_k(ks, val, vals[key])
                eq_rows.append({"organ": organ, "metric": key, "method": SLOT_TITLES.get(m, m),
                                "method_value": vals[key],
                                "equivalent_k": "" if np.isnan(k_eq) else f"{flag}{k_eq:.2f}"})
    if plot_curves:
        plot_annotator_curves(plot_curves, plot_values, CURVE_METRICS, int(np.median(plot_n_obs)),
                              os.path.join(out_root, "annotator_curves.png"))
    if curve_rows:
        pd.DataFrame(curve_rows).to_csv(os.path.join(out_root, "annotator_curve.csv"), index=False)
        eq = pd.DataFrame(eq_rows)
        eq.to_csv(os.path.join(out_root, "annotator_equivalent_k.csv"), index=False)
        print(f"\nAnnotator-equivalent k ({cli.curve_reps} rater draws per patient and k):")
        print(eq.pivot_table(index=["organ", "metric"], columns="method",
                             values="equivalent_k", aggfunc="first").to_string())
        print(f"Curves: {out_root}/annotator_curves.pdf")

# ---------------------------------------------------------------
# ACE, cosine similarity, uncertainty ratio and weighted Jaccard against the
# Dice loss weight, from every dice<w>/eval/ under --sweep_root evaluated so
# far (this run included when its --out_root is one of them).
# ---------------------------------------------------------------
if cli.sweep_root and os.path.isdir(cli.sweep_root):
    sweep = dice_weight_sweep_values(cli.sweep_root, list(METHODS), ORGANS)
    if sweep:
        sweep_path = os.path.join(cli.sweep_root, "dice_weight_sweep.png")
        plot_dice_weight_sweep(sweep, sweep_path, ORGANS)
        print(f"\nDice-weight sweep plot: {sweep_path}")
