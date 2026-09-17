import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import csv
import torch
import numpy as np
import matplotlib.pyplot as plt
from monai.networks.nets import UNet
from monai.metrics import HausdorffDistanceMetric, SurfaceDiceMetric
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from tqdm import tqdm

from engine.ValDataloader import get_dataloaders
from engine.TTA import MONAITTAPredictor
from plot_utils import (
    plot_case_results, plot_entropy_results,
    plot_sample_slices_multi_organ, plot_mean_std_multi_organ,
    plot_global_reliability, reference_crop,
)

# ---------------------------------------------------------------
# Config
# ---------------------------------------------------------------
checkpoint_path = r"C:\Users\Gustav\PycharmProjects\PythonProject\scripts\checkpoints\unet_lr0.0001_batch8_dropout0.3_res2_ch16x32x64x128x256\best_model.pth"
root_dir        = r"F:\dataset\LundProbe\lund-probe"
batch_size      = 1
threshold       = 0.5
num_workers     = 0
out_dir         = "TTA_results"
device          = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ORGANS = ["prostate", "urethra", "rectum"]
# UNet convert_labels: 0=bg  1=prostate  2=rectum  3=urethra
ORGAN_CHANNEL         = {"prostate": 1, "rectum": 2, "urethra": 3}
SURFACE_DICE_THRESHOLDS = {"prostate": 2.0, "urethra": 1.0, "rectum": 3.0}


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


def compute_surface_dice(pred, gt, thr):
    metric = SurfaceDiceMetric(
        include_background=False, class_thresholds=[thr], reduction="mean"
    )
    metric(pred, gt)
    return metric.aggregate().item()


def dice_np(a, b, eps=1e-6):
    return (2 * np.sum(a * b) + eps) / (np.sum(a) + np.sum(b) + eps)


def dice_distance(a, b):
    return 1 - dice_np(a, b)


def rbf_kernel(X, Y, sigma=1.0):
    dists = cdist(X, Y, metric="sqeuclidean")
    return np.exp(-dists / (2 * sigma ** 2))


def calibration_scores(probs, targets, n_bins=15):
    probs   = probs.reshape(-1)
    targets = targets.reshape(-1).float()
    bins    = torch.linspace(0, 1, n_bins + 1, device=probs.device)
    ece = 0.0
    ace = 0.0
    valid_bins = 0
    for i in range(n_bins):
        # the final bin is closed on the right, so a voxel at exactly
        # p == 1.0 is counted instead of falling outside every bin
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


def reliability_bins(probs, targets, n_bins=15):
    probs   = probs.reshape(-1)
    targets = targets.reshape(-1).float()
    bins    = torch.linspace(0, 1, n_bins + 1)
    xs, ys  = [], []
    for i in range(n_bins):
        # the final bin is closed on the right, so a voxel at exactly
        # p == 1.0 is counted instead of falling outside every bin
        upper = ((probs <= bins[i + 1]) if i == n_bins - 1
                 else (probs < bins[i + 1]))
        mask  = (probs >= bins[i]) & upper
        if mask.sum() > 0:
            xs.append(probs[mask].mean().item())
            ys.append(targets[mask].mean().item())
    return xs, ys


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
    The exception is ratio, which integrates over the whole volume and so is
    unaffected by either mask; see below.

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
      cos     the same overlap without subtracting the means, i.e. cosine
              similarity. Std maps are non-negative with a meaningful zero, so
              centring imposes an arbitrary reference that also shifts with the
              mask. Bounded [0, 1]: 1 = proportional maps, 0 = disjoint.
      mae_gt  sum |pred_std - gt_std| over the union, divided by the number of
              GT-uncertain voxels. The denominator does not depend on the model,
              so uncertainty invented where the observers agreed is penalised
              rather than averaged away. An error density, not bounded by 1.
      ratio   total predicted std over the whole volume divided by total GT
              std: does the model produce the right *amount* of uncertainty?
              1.0 is correct, below 1 too little, above 1 too much. gt_std is 0
              wherever the observers agreed, so the denominator already equals
              the sum over the GT-uncertain voxels - this metric needs no mask
              and, alone among the entries here, does not depend on lo/hi.
              Unbounded above. It scores amount only, not placement: a model
              can score 1.0 with every uncertain voxel in the wrong place, so
              read it next to wjac/cos. Aggregate in log space or by median -
              the arithmetic mean of a ratio is biased towards "too much".
      wjac    weighted Jaccard (Ruzicka) similarity of the two std maps over the
              union mask: sum min(gt, pred) / sum max(gt, pred), equivalently
              1 - sum|gt - pred| / sum max(gt, pred). Bounded [0, 1], 1 = the
              maps are identical. Unlike ncc/cos this is NOT scale-invariant -
              a map that is uniformly half the right size scores 0.5 - so it
              answers placement and magnitude together in one number.

    All are nan if the observers agree everywhere for this organ/case; ncc is
    additionally nan if either map is constant on the union.
    """
    def flat(a):
        return torch.as_tensor(a).detach().cpu().reshape(-1).float()
    pred, gt = flat(pred_std), flat(gt_std)
    pm, gm   = flat(pred_mean), flat(gt_mean)
    gunc  = (gm > lo) & (gm < hi)
    mask  = gunc | ((pm > lo) & (pm < hi))
    n     = int(mask.sum())
    n_gt  = int(gunc.sum())
    if n == 0 or n_gt == 0:
        return {"ncc": float("nan"), "cos": float("nan"),
                "mae_gt": float("nan"), "ratio": float("nan"),
                "wjac": float("nan")}
    gt_tot = gt.sum()
    ratio  = ((pred.sum() / gt_tot).item()
              if float(gt_tot) > 0 else float("nan"))
    pred   = pred[mask]
    gt     = gt[mask]
    mae_gt = (pred - gt).abs().sum().item() / n_gt
    cos    = (torch.sum(pred * gt)
              / torch.sqrt(torch.sum(pred ** 2) * torch.sum(gt ** 2) + eps)).item()
    sum_max = torch.maximum(pred, gt).sum()
    wjac    = ((torch.minimum(pred, gt).sum() / sum_max).item()
               if float(sum_max) > 0 else float("nan"))
    if n < 2 or pred.var() < 1e-20 or gt.var() < 1e-20:
        ncc = float("nan")
    else:
        pc    = pred - pred.mean()
        gc    = gt - gt.mean()
        denom = torch.sqrt(torch.sum(pc ** 2) * torch.sum(gc ** 2) + eps)
        ncc   = (torch.sum(pc * gc) / denom).item()
    return {"ncc": ncc, "cos": cos, "mae_gt": mae_gt, "ratio": ratio,
            "wjac": wjac}


def generalized_energy_distance(preds, gts):
    d_sy     = np.mean([dice_distance(p, g) for p in preds for g in gts])
    pairs_ss = [dice_distance(preds[i], preds[j])
                for i in range(len(preds)) for j in range(len(preds)) if i != j]
    d_ss     = np.mean(pairs_ss) if pairs_ss else 0.0
    pairs_yy = [dice_distance(gts[i], gts[j])
                for i in range(len(gts)) for j in range(len(gts)) if i != j]
    d_yy     = np.mean(pairs_yy) if pairs_yy else 0.0
    return 2 * d_sy - d_ss - d_yy


def hungarian_matching(preds, gts):
    cost = np.array([[dice_distance(p, g) for g in gts] for p in preds])
    row_ind, col_ind = linear_sum_assignment(cost)
    return cost[row_ind, col_ind].mean()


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
# Load model
# ---------------------------------------------------------------
model = UNet(
    spatial_dims=3,
    in_channels=1,
    out_channels=4,
    channels=(16, 32, 64, 128, 256),
    strides=(2, 2, 2, 2),
    num_res_units=2,
    dropout=0.3,
    act="relu",
    norm="batch",
)

checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()

predictor = MONAITTAPredictor(model, device=device)

# ---------------------------------------------------------------
# Load data
# ---------------------------------------------------------------
test_loader = get_dataloaders(
    root_dir=root_dir,
    batch_size=batch_size,
    num_workers=num_workers,
    dataset_type="basePart",
)
os.makedirs(out_dir, exist_ok=True)

all_results   = []
accum_probs   = {o: [] for o in ORGANS}
accum_targets = {o: [] for o in ORGANS}

# ---------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------
for case_idx, batch_data in enumerate(tqdm(test_loader, desc="Evaluating TTA")):
    images = batch_data["image"].to(device)
    B      = images.shape[0]

    try:
        spacing = batch_data["image"].meta["pixdim"][0, 1:4].cpu().numpy().astype(np.float32)
    except (KeyError, AttributeError):
        spacing = np.array([1.0, 1.0, 3.0], dtype=np.float32)

    gt_raw = {
        "prostate": batch_data["prostate"].to(device),
        "urethra":  batch_data["urethra"].to(device),
        "rectum":   batch_data["rectum"].to(device),
    }

    # Per-annotator urethra subtraction for prostate GT
    prostate_adj = (gt_raw["prostate"] - gt_raw["urethra"]).clamp(min=0)

    gt_mean = {o: gt_raw[o].mean(dim=1) for o in ORGANS}   # (B, 1, H, W, D)
    gt_mean["prostate"] = prostate_adj.mean(dim=1)
    gt_bin  = {o: (gt_mean[o] >= threshold).float() for o in ORGANS}

    with torch.no_grad():
        tta_preds = predictor.predict(images)   # (N_TTA, B, C, H, W, D) on CPU
    tta_preds = tta_preds.to(device)
    N_TTA = tta_preds.shape[0]

    for b in range(B):
        case_name = f"case_{case_idx}_b{b}"
        img_np    = images[b, 0].cpu().numpy()
        row       = {"case": case_name}

        organ_samples_pred = {}
        organ_samples_gt   = {}
        organ_mean_std     = {}
        for organ in ORGANS:
            ch = ORGAN_CHANNEL[organ]

            # --- predictions ---
            samples_tensor = tta_preds[:, b, ch]               # (N_TTA, H, W, D)
            pred_samples   = [samples_tensor[s].cpu().numpy() for s in range(N_TTA)]
            pred_mean_b    = samples_tensor.mean(dim=0).unsqueeze(0).unsqueeze(0)  # (1,1,H,W,D)
            pred_std_b     = samples_tensor.std(dim=0).cpu().numpy()              # (H,W,D)

            # --- ground truth ---
            gt_mean_b = gt_mean[organ][b:b+1]          # (1, 1, H, W, D)
            gt_bin_b  = gt_bin[organ][b:b+1]           # (1, 1, H, W, D)
            pred_bin_b = (pred_mean_b >= threshold).float()

            if organ == "prostate":
                gt_obs = [
                    np.clip(
                        gt_raw["prostate"][b, g, 0].cpu().numpy()
                        - gt_raw["urethra"][b, g, 0].cpu().numpy(),
                        0, 1,
                    )
                    for g in range(gt_raw["prostate"].shape[1])
                ]
                gt_std_np = prostate_adj[b, :, 0].float().std(dim=0).cpu().numpy()
            else:
                gt_obs    = [gt_raw[organ][b, g, 0].cpu().numpy()
                             for g in range(gt_raw[organ].shape[1])]
                gt_std_np = gt_raw[organ][b, :, 0].float().std(dim=0).cpu().numpy()

            gt_mean_np = gt_mean[organ][b, 0].cpu().numpy()
            mean_np    = pred_mean_b[0, 0].cpu().numpy()

            # --- scalar metrics ---
            row[f"dice_{organ}"]         = dice_3d(pred_bin_b, gt_bin_b).item()
            row[f"hd_{organ}"]           = compute_hd(pred_bin_b, gt_bin_b, spacing)
            row[f"surface_dice_{organ}"] = compute_surface_dice(
                pred_bin_b, gt_bin_b, SURFACE_DICE_THRESHOLDS[organ]
            )
            ece, ace = calibration_scores(pred_mean_b.squeeze(), gt_mean_b.squeeze())
            row[f"ece_{organ}"] = f"{ece:.12f}"
            row[f"ace_{organ}"] = f"{ace:.12f}"
            row[f"NCC_{organ}"] = ncc_3d(pred_mean_b, gt_mean_b)
            sm = std_map_metrics(pred_std_b, gt_std_np,
                                   pred_mean_b, gt_mean_b)
            row[f"NCC_std_{organ}"]     = sm["ncc"]
            row[f"cosNCC_std_{organ}"]   = sm["cos"]
            row[f"MAEgt_std_{organ}"]   = sm["mae_gt"]
            row[f"ratio_std_{organ}"]    = sm["ratio"]
            row[f"wjac_std_{organ}"]      = sm["wjac"]
            row[f"ged_{organ}"] = generalized_energy_distance(pred_samples, gt_obs)
            row[f"mmd_{organ}"] = maximum_mean_discrepancy(pred_samples, gt_obs)
            row[f"hm_{organ}"]  = hungarian_matching(pred_samples, gt_obs)

            # --- shared z + crop from GT so all plots use identical window ---
            z_ref, crop_ref = reference_crop(gt_mean_np)

            plot_case_results(
                img_np,
                gt_bin_b[0, 0].cpu().numpy(),
                pred_bin_b[0, 0].cpu().numpy(),
                organ, case_name,
                os.path.join(out_dir, "plots"),
                z=z_ref, crop=crop_ref,
            )
            plot_entropy_results(
                img_np,
                entropy_map(pred_mean_b[0, 0]).cpu().numpy() / np.log(2),
                entropy_map(gt_mean_b[0, 0]).cpu().numpy() / np.log(2),
                case_name, organ,
                os.path.join(out_dir, "entropy_plots"),
                title_prefix="TTA ",
                z=z_ref, crop=crop_ref,
            )
            organ_samples_pred[organ] = {"samples": pred_samples, "z": z_ref, "crop": crop_ref}
            organ_samples_gt[organ]   = {"samples": gt_obs,       "z": z_ref, "crop": crop_ref}
            organ_mean_std[organ] = {
                "mean_np": mean_np, "std_np": pred_std_b,
                "gt_mean_np": gt_mean_np, "gt_std_np": gt_std_np,
                "z": z_ref, "crop": crop_ref,
            }

            accum_probs[organ].append(pred_mean_b.cpu())
            accum_targets[organ].append(gt_mean_b.cpu())

        plot_sample_slices_multi_organ(
            img_np, organ_samples_pred, case_name,
            os.path.join(out_dir, "sample_slices"),
            sample_label_prefix="T",
        )
        plot_sample_slices_multi_organ(
            img_np, organ_samples_gt, case_name,
            os.path.join(out_dir, "sample_slices_gt"),
            sample_label_prefix="A",
        )
        plot_mean_std_multi_organ(
            organ_mean_std, case_name,
            os.path.join(out_dir, "mean_std_plots"),
        )
        all_results.append(row)

# ---------------------------------------------------------------
# Save CSV
# ---------------------------------------------------------------
fieldnames = ["case"]
for o in ORGANS:
    fieldnames += [
        f"dice_{o}", f"hd_{o}", f"surface_dice_{o}",
        f"ece_{o}", f"ace_{o}", f"NCC_{o}",
        f"NCC_std_{o}", f"cosNCC_std_{o}", f"MAEgt_std_{o}", f"ratio_std_{o}", f"wjac_std_{o}",
        f"ged_{o}", f"mmd_{o}", f"hm_{o}",
    ]

csv_path = os.path.join(out_dir, "eval_results.csv")
with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(all_results)

# ---------------------------------------------------------------
# Global reliability diagram
# ---------------------------------------------------------------
stats_dict = {}
for organ in ORGANS:
    if accum_probs[organ]:
        all_p = torch.cat(accum_probs[organ],   dim=0)
        all_t = torch.cat(accum_targets[organ], dim=0)
        stats_dict[organ] = reliability_bins(all_p, all_t)

plot_global_reliability(stats_dict, os.path.join(out_dir, "global_reliability.png"),
                        panel_label="C")
print("Saved global reliability diagram.")

# ---------------------------------------------------------------
# Summary
# ---------------------------------------------------------------
print(f"\nCases evaluated: {len(all_results)}")
for organ in ORGANS:
    vals = [r[f"dice_{organ}"] for r in all_results if f"dice_{organ}" in r]
    if vals:
        print(f"Mean Dice {organ:10s}: {np.mean(vals):.4f}  ±  {np.std(vals):.4f}")

print(f"\nResults saved to: {csv_path}")
