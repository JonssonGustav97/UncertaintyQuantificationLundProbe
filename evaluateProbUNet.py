import os
import torch
import numpy as np
import csv
from monai.metrics import HausdorffDistanceMetric, SurfaceDiceMetric
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment

from engine.ValDataloader import get_dataloaders
from engine.probabilisticUNet import ProbabilisticUnet3D

# -----------------------------
# Settings
# -----------------------------
checkpoint_path = r"C:\Users\Gustav\PycharmProjects\PythonProject\scripts\checkpoints\lr0.0001_beta1.0_latent12/best_model.pth"
root_dir = "database/LUNDPROBE_TEST"

num_samples = 8
threshold = 0.5
batch_size = 1

out_dir = "probunet3d_results_test"
os.makedirs(out_dir, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def dice_3d(pred, target, eps=1e-6):
    intersection = (pred * target).sum(dim=(1, 2, 3, 4))
    denom = pred.sum(dim=(1, 2, 3, 4)) + target.sum(dim=(1, 2, 3, 4))
    return (2 * intersection + eps) / (denom + eps)


def compute_hd(pred, gt, spacing):
    metric = HausdorffDistanceMetric(
        include_background=False, percentile=95, reduction="mean", distance_metric="euclidean"
    )
    metric(pred, gt, spacing=tuple(spacing.tolist()))
    return metric.aggregate().item()


def compute_surface_dice(pred, gt, threshold):
    metric = SurfaceDiceMetric(
        include_background=False, class_thresholds=[threshold], reduction="mean"
    )
    metric(pred, gt)
    return metric.aggregate().item()


def dice_np(a, b, eps=1e-6):
    intersection = np.sum(a * b)
    return (2 * intersection + eps) / (np.sum(a) + np.sum(b) + eps)


def dice_distance(a, b):
    return 1 - dice_np(a, b)


def rbf_kernel(X, Y, sigma=1.0):
    dists = cdist(X, Y, metric="sqeuclidean")
    return np.exp(-dists / (2 * sigma**2))


def calibration_scores(probs, targets, n_bins=15):
    probs = probs.reshape(-1)
    targets = targets.reshape(-1).float()
    bins = torch.linspace(0, 1, n_bins + 1, device=probs.device)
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
            bin_conf = probs[mask].mean()
            bin_acc = targets[mask].mean()
            bin_error = torch.abs(bin_acc - bin_conf)
            ece += (mask.sum().float() / probs.numel()) * bin_error
            ace += bin_error
            valid_bins += 1
    if valid_bins > 0:
        ace = ace / valid_bins
    return ece.item(), ace.item()


def reliability_bins(probs, targets, n_bins=15):
    probs = probs.reshape(-1)
    targets = targets.reshape(-1).float()
    bins = torch.linspace(0, 1, n_bins + 1)
    xs = []
    ys = []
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


def plot_global_reliability(p_stats, u_stats, r_stats, save_path):
    plt.figure(figsize=(8, 8))
    plt.plot([0, 1], [0, 1], "--", color="black", linewidth=2, label="Perfect Calibration")
    plt.plot(p_stats[0], p_stats[1], marker="o", linewidth=2, label="Prostate")
    plt.plot(u_stats[0], u_stats[1], marker="s", linewidth=2, label="Urethra")
    plt.plot(r_stats[0], r_stats[1], marker="^", linewidth=2, label="Rectum")
    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Observed Frequency")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=20)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def ncc_3d(pred, target, eps=1e-8):
    if pred.dim() == 5:
        pred = pred.reshape(-1)
        target = target.reshape(-1)
    else:
        pred = pred.flatten()
        target = target.flatten()
    pred = pred - pred.mean()
    target = target - target.mean()
    numerator = torch.sum(pred * target)
    denominator = torch.sqrt(torch.sum(pred**2) * torch.sum(target**2) + eps)
    return (numerator / denominator).item()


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
    d_sy = np.mean([dice_distance(p, g) for p in preds for g in gts])
    d_ss = np.mean([
        dice_distance(preds[i], preds[j])
        for i in range(len(preds)) for j in range(len(preds)) if i != j
    ])
    d_yy = np.mean([
        dice_distance(gts[i], gts[j])
        for i in range(len(gts)) for j in range(len(gts)) if i != j
    ])
    return 2 * d_sy - d_ss - d_yy


def hungarian_matching(preds, gts):
    cost = np.zeros((len(preds), len(gts)))
    for i, p in enumerate(preds):
        for j, g in enumerate(gts):
            cost[i, j] = dice_distance(p, g)
    row_ind, col_ind = linear_sum_assignment(cost)
    return cost[row_ind, col_ind].mean()


def maximum_mean_discrepancy(X, Y):
    X_flat = np.array([x.flatten() for x in X])
    Y_flat = np.array([y.flatten() for y in Y])
    dists = cdist(X_flat, Y_flat, "sqeuclidean")
    sigma = np.median(dists)
    Kxx = rbf_kernel(X_flat, X_flat, sigma)
    Kyy = rbf_kernel(Y_flat, Y_flat, sigma)
    Kxy = rbf_kernel(X_flat, Y_flat, sigma)
    n = X_flat.shape[0]
    m = Y_flat.shape[0]
    return (
        (Kxx.sum() - np.trace(Kxx)) / (n * (n - 1))
        + (Kyy.sum() - np.trace(Kyy)) / (m * (m - 1))
        - 2 * Kxy.mean()
    )


def entropy_map(prob_map, eps=1e-8):
    if prob_map.dim() == 4:
        prob_map = prob_map.squeeze(0)
    return -(
        prob_map * torch.log(prob_map + eps)
        + (1 - prob_map) * torch.log(1 - prob_map + eps)
    )


def plot_case_results(image, gt_mask, pred_mask, organ_name, case_name, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    fg = np.where(gt_mask > 0)
    z = int(np.median(fg[2])) if len(fg[2]) > 0 else image.shape[2] // 2
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].imshow(image[:, :, z], cmap="gray")
    axes[0].imshow(gt_mask[:, :, z], cmap="Reds", alpha=0.45)
    axes[0].set_title(f"{organ_name}: GT")
    axes[0].axis("off")
    axes[1].imshow(image[:, :, z], cmap="gray")
    axes[1].imshow(pred_mask[:, :, z], cmap="Blues", alpha=0.45)
    axes[1].set_title(f"{organ_name}: Mean Prediction")
    axes[1].axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{case_name}_{organ_name}.png"), dpi=200, bbox_inches="tight")
    plt.close()


def plot_entropy_results(image, pred_entropy, gt_entropy, case_name, organ_name, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    z = image.shape[2] // 2
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].imshow(image[:, :, z], cmap="gray")
    axes[0].imshow(pred_entropy[:, :, z], cmap="hot", alpha=0.65)
    axes[0].set_title("ProbUNet Entropy")
    axes[0].axis("off")
    axes[1].imshow(image[:, :, z], cmap="gray")
    axes[1].imshow(gt_entropy[:, :, z], cmap="hot", alpha=0.65)
    axes[1].set_title("GT Entropy")
    axes[1].axis("off")
    plt.tight_layout()
    plt.savefig(
        os.path.join(save_dir, f"{case_name}_{organ_name}_entropy.png"),
        dpi=200, bbox_inches="tight"
    )
    plt.close()


# -----------------------------
# Load data + model
# -----------------------------
test_loader = get_dataloaders(root_dir=root_dir, batch_size=batch_size, dataset_type="basePart")

model = ProbabilisticUnet3D(
    input_channels=1,
    num_classes=4,
    num_filters=[8, 16, 32, 64, 128],
    latent_dim=12,
    no_convs_fcomb=12,
    beta=1
).to(device)

checkpoint = torch.load(checkpoint_path, map_location=device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
print("Loaded checkpoint:", checkpoint_path)

# -----------------------------
# Evaluation
# -----------------------------
all_results = []
all_probs_p, all_targets_p = [], []
all_probs_u, all_targets_u = [], []
all_probs_r, all_targets_r = [], []

with torch.no_grad():
    for case_idx, batch in enumerate(tqdm(test_loader, desc="Evaluating")):
        images = batch["image"].to(device)
        meta = batch["image"].meta
        pixdim = meta["pixdim"]
        spacing = pixdim[0, 1:4].cpu().numpy().astype(np.float32)
        gt_prostate = batch["prostate"].to(device)
        gt_urethra = batch["urethra"].to(device)
        gt_prostate = gt_prostate - gt_urethra
        gt_rectum = batch["rectum"].to(device)
        B = images.shape[0]

        samples = []
        for _ in range(num_samples):
            model.forward(images, None, training=False)
            logits = model.sample(testing=True)
            probs = torch.softmax(logits, dim=1)
            samples.append(probs)
        samples = torch.stack(samples)

        mean_prob = samples.mean(dim=0)
        pred_prostate = mean_prob[:, 1:2]
        pred_urethra = mean_prob[:, 2:3]
        pred_rectum = mean_prob[:, 3:4]

        gt_prostate_mean = gt_prostate.mean(dim=1)
        gt_urethra_mean = gt_urethra.mean(dim=1)
        gt_rectum_mean = gt_rectum.mean(dim=1)

        # Std maps: over the stochastic samples for the prediction, over the
        # observers for the GT. Used by std_map_metrics.
        std_prob = samples.std(dim=0)                            # (B, C, H, W, D)
        pred_std_prostate = std_prob[:, 1:2]
        pred_std_urethra  = std_prob[:, 2:3]
        pred_std_rectum   = std_prob[:, 3:4]
        # clamp(min=0) to match the prostate-minus-urethra convention the other
        # eval scripts use, so NCC_std is comparable across methods
        gt_prostate_std = gt_prostate.clamp(min=0).float().std(dim=1)   # (B,1,H,W,D)
        gt_urethra_std  = gt_urethra.float().std(dim=1)
        gt_rectum_std   = gt_rectum.float().std(dim=1)

        entropy_gt = entropy_map(gt_prostate_mean) / np.log(2)
        entropy_pred_prostate = entropy_map(pred_prostate) / np.log(2)
        entropy_pred_rectum = entropy_map(pred_rectum) / np.log(2)
        entropy_pred_urethra = entropy_map(pred_urethra) / np.log(2)

        all_probs_p.append(pred_prostate.detach().cpu())
        all_targets_p.append(gt_prostate_mean.detach().cpu())
        all_probs_u.append(pred_urethra.detach().cpu())
        all_targets_u.append(gt_urethra_mean.detach().cpu())
        all_probs_r.append(pred_rectum.detach().cpu())
        all_targets_r.append(gt_rectum_mean.detach().cpu())

        ece_p, ace_p = calibration_scores(pred_prostate, gt_prostate_mean)
        ece_u, ace_u = calibration_scores(pred_urethra, gt_urethra_mean)
        ece_r, ace_r = calibration_scores(pred_rectum, gt_rectum_mean)

        ncc_prob_p = ncc_3d(pred_prostate, gt_prostate_mean)
        ncc_prob_u = ncc_3d(pred_urethra, gt_urethra_mean)
        ncc_prob_r = ncc_3d(pred_rectum, gt_rectum_mean)

        pred_prostate_bin = (pred_prostate > threshold).float()
        pred_urethra_bin = (pred_urethra > threshold).float()
        pred_rectum_bin = (pred_rectum > threshold).float()
        gt_prostate_bin = (gt_prostate_mean > threshold).float()
        gt_urethra_bin = (gt_urethra_mean > threshold).float()
        gt_rectum_bin = (gt_rectum_mean > threshold).float()

        sm_p = std_map_metrics(pred_std_prostate, gt_prostate_std,
                               pred_prostate, gt_prostate_mean)
        sm_u = std_map_metrics(pred_std_urethra, gt_urethra_std,
                               pred_urethra, gt_urethra_mean)
        sm_r = std_map_metrics(pred_std_rectum, gt_rectum_std,
                               pred_rectum, gt_rectum_mean)

        for b in range(B):
            case_name = f"case_{case_idx}_batch_{b}"
            img_np = images[b, 0].cpu().numpy()
            plot_case_results(img_np, gt_prostate_bin[b, 0].cpu().numpy(), pred_prostate_bin[b, 0].cpu().numpy(), "prostate", case_name, os.path.join(out_dir, "plots"))
            plot_case_results(img_np, gt_urethra_bin[b, 0].cpu().numpy(), pred_urethra_bin[b, 0].cpu().numpy(), "urethra", case_name, os.path.join(out_dir, "plots"))
            plot_case_results(img_np, gt_rectum_bin[b, 0].cpu().numpy(), pred_rectum_bin[b, 0].cpu().numpy(), "rectum", case_name, os.path.join(out_dir, "plots"))
            plot_entropy_results(img_np, entropy_pred_prostate[b, 0].cpu().numpy(), entropy_gt[b, 0].cpu().numpy(), case_name, "prostate", os.path.join(out_dir, "entropy_plots"))
            plot_entropy_results(img_np, entropy_pred_urethra[b, 0].cpu().numpy(), entropy_map(gt_urethra_mean[b, 0]).cpu().numpy() / np.log(2), case_name, "urethra", os.path.join(out_dir, "entropy_plots"))
            plot_entropy_results(img_np, entropy_pred_rectum[b, 0].cpu().numpy(), entropy_map(gt_rectum_mean[b, 0]).cpu().numpy() / np.log(2), case_name, "rectum", os.path.join(out_dir, "entropy_plots"))

        dice_p = dice_3d(pred_prostate_bin, gt_prostate_bin).item()
        dice_u = dice_3d(pred_urethra_bin, gt_urethra_bin).item()
        dice_r = dice_3d(pred_rectum_bin, gt_rectum_bin).item()

        sd_p = compute_surface_dice(pred_prostate_bin, gt_prostate_bin, 2.0)
        sd_u = compute_surface_dice(pred_urethra_bin, gt_urethra_bin, 1.0)
        sd_r = compute_surface_dice(pred_rectum_bin, gt_rectum_bin, 3.0)

        hd_p = compute_hd(pred_prostate_bin, gt_prostate_bin, spacing)
        hd_u = compute_hd(pred_urethra_bin, gt_urethra_bin, spacing)
        hd_r = compute_hd(pred_rectum_bin, gt_rectum_bin, spacing)

        for b in range(B):
            gt_p = gt_prostate[b]
            gt_u = gt_urethra[b]
            gt_r = gt_rectum[b]

            gt_samples_p = [gt_p[g, 0].cpu().numpy() for g in range(gt_p.shape[0])]
            gt_samples_u = [gt_u[g, 0].cpu().numpy() for g in range(gt_u.shape[0])]
            gt_samples_r = [gt_r[g, 0].cpu().numpy() for g in range(gt_r.shape[0])]

            pred_samples_p = [samples[s, b][1].cpu().numpy() for s in range(num_samples)]
            pred_samples_u = [samples[s, b][2].cpu().numpy() for s in range(num_samples)]
            pred_samples_r = [samples[s, b][3].cpu().numpy() for s in range(num_samples)]

            all_results.append({
                "case": f"case_{case_idx}_batch_{b}",
                "dice_prostate": dice_p, "dice_urethra": dice_u, "dice_rectum": dice_r,
                "ece_prostate": f"{ece_p:.12f}", "ace_prostate": f"{ace_p:.12f}",
                "ece_urethra": f"{ece_u:.12f}", "ace_urethra": f"{ace_u:.12f}",
                "ece_rectum": f"{ece_r:.12f}", "ace_rectum": f"{ace_r:.12f}",
                "ged_prostate": generalized_energy_distance(pred_samples_p, gt_samples_p),
                "ged_urethra": generalized_energy_distance(pred_samples_u, gt_samples_u),
                "ged_rectum": generalized_energy_distance(pred_samples_r, gt_samples_r),
                "mmd_prostate": maximum_mean_discrepancy(pred_samples_p, gt_samples_p),
                "mmd_urethra": maximum_mean_discrepancy(pred_samples_u, gt_samples_u),
                "mmd_rectum": maximum_mean_discrepancy(pred_samples_r, gt_samples_r),
                "hm_prostate": hungarian_matching(pred_samples_p, gt_samples_p),
                "hm_urethra": hungarian_matching(pred_samples_u, gt_samples_u),
                "hm_rectum": hungarian_matching(pred_samples_r, gt_samples_r),
                "NCC_prostate": ncc_prob_p, "NCC_urethra": ncc_prob_u, "NCC_rectum": ncc_prob_r,
                "NCC_std_prostate": sm_p["ncc"], "NCC_std_urethra": sm_u["ncc"],
                "NCC_std_rectum": sm_r["ncc"],
                "cosNCC_std_prostate": sm_p["cos"], "cosNCC_std_urethra": sm_u["cos"],
                "cosNCC_std_rectum": sm_r["cos"],
                "MAEgt_std_prostate": sm_p["mae_gt"], "MAEgt_std_urethra": sm_u["mae_gt"],
                "MAEgt_std_rectum": sm_r["mae_gt"],
                "ratio_std_prostate": sm_p["ratio"], "ratio_std_urethra": sm_u["ratio"],
                "ratio_std_rectum": sm_r["ratio"],
                "wjac_std_prostate": sm_p["wjac"], "wjac_std_urethra": sm_u["wjac"],
                "wjac_std_rectum": sm_r["wjac"],
                "hd_prostate": hd_p, "hd_urethra": hd_u, "hd_rectum": hd_r,
                "surface_dice_prostate": sd_p, "surface_dice_urethra": sd_u, "surface_dice_rectum": sd_r,
            })

csv_path = os.path.join(out_dir, "eval_results.csv")
fieldnames = [
    "case", "dice_prostate", "dice_urethra", "dice_rectum",
    "ece_prostate", "ace_prostate", "ece_urethra", "ace_urethra", "ece_rectum", "ace_rectum",
    "ged_prostate", "ged_urethra", "ged_rectum",
    "mmd_prostate", "mmd_urethra", "mmd_rectum",
    "hm_prostate", "hm_urethra", "hm_rectum",
    "NCC_prostate", "NCC_urethra", "NCC_rectum",
    "NCC_std_prostate", "NCC_std_urethra", "NCC_std_rectum",
    "cosNCC_std_prostate", "cosNCC_std_urethra", "cosNCC_std_rectum",
    "MAEgt_std_prostate", "MAEgt_std_urethra", "MAEgt_std_rectum",
    "ratio_std_prostate", "ratio_std_urethra", "ratio_std_rectum",
    "wjac_std_prostate", "wjac_std_urethra", "wjac_std_rectum",
    "hd_prostate", "hd_urethra", "hd_rectum",
    "surface_dice_prostate", "surface_dice_urethra", "surface_dice_rectum",
]
with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(all_results)

all_probs_p = torch.cat(all_probs_p, dim=0)
all_targets_p = torch.cat(all_targets_p, dim=0)
all_probs_u = torch.cat(all_probs_u, dim=0)
all_targets_u = torch.cat(all_targets_u, dim=0)
all_probs_r = torch.cat(all_probs_r, dim=0)
all_targets_r = torch.cat(all_targets_r, dim=0)

stats_p = reliability_bins(all_probs_p, all_targets_p)
stats_u = reliability_bins(all_probs_u, all_targets_u)
stats_r = reliability_bins(all_probs_r, all_targets_r)
plot_global_reliability(stats_p, stats_u, stats_r, os.path.join(out_dir, "global_reliability.png"))
print("Saved global reliability diagram.")

dice_p = [r["dice_prostate"] for r in all_results]
dice_u = [r["dice_urethra"] for r in all_results]
dice_r = [r["dice_rectum"] for r in all_results]
print("Cases:", len(all_results))
print("Mean Dice Prostate:", np.mean(dice_p))
print("Mean Dice Urethra:", np.mean(dice_u))
print("Mean Dice Rectum:", np.mean(dice_r))
print("Results saved to:", csv_path)
