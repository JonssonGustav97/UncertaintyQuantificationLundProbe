import os
import torch
import numpy as np
import csv
from monai.metrics import HausdorffDistanceMetric, SurfaceDiceMetric
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment

# from dataloader import get_dataloaders
# from dataloaderV2 import get_dataloaders
from ValDataloader import get_dataloaders
from probabilisticUNet import ProbabilisticUnet3D
import matplotlib.pyplot as plt

# -----------------------------
# Settings
# -----------------------------
checkpoint_path = "datatbase/models/probunet3d_epoch_500.pth"
root_dir = "datatbase/LUNDPROBE_TEST"

num_samples = 8
threshold = 0.5
batch_size = 1

out_dir = "probunet3d_results_test"
os.makedirs(out_dir, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -----------------------------
# Dice
# -----------------------------
def dice_3d(pred, target, eps=1e-6):

    intersection = (pred * target).sum(dim=(1, 2, 3, 4))
    denom = pred.sum(dim=(1, 2, 3, 4)) + target.sum(dim=(1, 2, 3, 4))

    return (2 * intersection + eps) / (denom + eps)


def compute_hd(pred, gt, spacing):
    metric = HausdorffDistanceMetric(
        include_background=False,
        percentile=95,
        reduction="mean",
        distance_metric="euclidean",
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
    """
    probs:   (N, C, H, W, D) softmax probabilities
    targets: (N, C, H, W, D) one-hot ground truth
    """

    probs = probs.reshape(-1)
    targets = targets.reshape(-1).float()

    bins = torch.linspace(0, 1, n_bins + 1, device=probs.device)

    ece = 0.0
    ace = 0.0
    valid_bins = 0

    for i in range(n_bins):

        mask = (probs >= bins[i]) & (probs < bins[i + 1])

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

        mask = (probs >= bins[i]) & (probs < bins[i + 1])

        if mask.sum() > 0:
            conf = probs[mask].mean().item()
            acc = targets[mask].mean().item()

            xs.append(conf)
            ys.append(acc)

    return xs, ys


def plot_global_reliability(p_stats, u_stats, r_stats, save_path):

    plt.figure(figsize=(8, 8))

    plt.plot(
        [0, 1], [0, 1], "--", color="black", linewidth=2, label="Perfect Calibration"
    )

    plt.plot(p_stats[0], p_stats[1], marker="o", linewidth=2, label="Prostate")

    plt.plot(u_stats[0], u_stats[1], marker="s", linewidth=2, label="Urethra")

    plt.plot(r_stats[0], r_stats[1], marker="^", linewidth=2, label="Rectum")

    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Observed Frequency")
    plt.title("Global Reliability Diagram")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def ncc_3d(pred, target, eps=1e-8):
    """
    pred, target: torch tensors (B,1,H,W,D) or (H,W,D)
    """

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


# -----------------------------
# GED
# -----------------------------
def generalized_energy_distance(preds, gts):

    d_sy = np.mean([dice_distance(p, g) for p in preds for g in gts])
    d_ss = np.mean(
        [
            dice_distance(preds[i], preds[j])
            for i in range(len(preds))
            for j in range(len(preds))
            if i != j
        ]
    )
    d_yy = np.mean(
        [
            dice_distance(gts[i], gts[j])
            for i in range(len(gts))
            for j in range(len(gts))
            if i != j
        ]
    )

    return 2 * d_sy - d_ss - d_yy


# -----------------------------
# Hungarian Matching
# -----------------------------
def hungarian_matching(preds, gts):

    cost = np.zeros((len(preds), len(gts)))

    for i, p in enumerate(preds):
        for j, g in enumerate(gts):
            cost[i, j] = dice_distance(p, g)

    row_ind, col_ind = linear_sum_assignment(cost)

    return cost[row_ind, col_ind].mean()


# -----------------------------
# MMD
# -----------------------------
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

    mmd = (
        (Kxx.sum() - np.trace(Kxx)) / (n * (n - 1))
        + (Kyy.sum() - np.trace(Kyy)) / (m * (m - 1))
        - 2 * Kxy.mean()
    )

    return mmd


def entropy_map(prob_map, eps=1e-8):
    """
    Works for single-channel probability maps.
    prob_map: (H,W,D) or (1,H,W,D)
    """
    if prob_map.dim() == 4:
        prob_map = prob_map.squeeze(0)

    entropy = -(
        prob_map * torch.log(prob_map + eps)
        + (1 - prob_map) * torch.log(1 - prob_map + eps)
    )

    return entropy


def plot_case_results(
    image,
    gt_mask,
    pred_mask,
    organ_name,
    case_name,
    save_dir,
):
    """
    image    : (H,W,D)
    gt_mask  : (H,W,D)
    pred_mask: (H,W,D)
    """

    os.makedirs(save_dir, exist_ok=True)
    fg = np.where(gt_mask > 0)

    if len(fg[2]) > 0:
        z = int(np.median(fg[2]))
    else:
        z = image.shape[2] // 2

    img_slice = image[:, :, z]
    gt_slice = gt_mask[:, :, z]
    pred_slice = pred_mask[:, :, z]

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    axes[0].imshow(img_slice, cmap="gray")
    axes[0].imshow(gt_slice, cmap="Reds", alpha=0.45)
    axes[0].set_title(f"{organ_name}: GT")
    axes[0].axis("off")

    axes[1].imshow(img_slice, cmap="gray")
    axes[1].imshow(pred_slice, cmap="Blues", alpha=0.45)
    axes[1].set_title(f"{organ_name}: Mean Prediction")
    axes[1].axis("off")

    plt.tight_layout()

    save_path = os.path.join(save_dir, f"{case_name}_{organ_name}.png")
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_entropy_results(
    image,
    pred_entropy,
    gt_entropy,
    case_name,
    organ_name,
    save_dir,
):
    os.makedirs(save_dir, exist_ok=True)

    z = image.shape[2] // 2

    img_slice = image[:, :, z]
    pred_slice = pred_entropy[:, :, z]
    gt_slice = gt_entropy[:, :, z]

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    axes[0].imshow(img_slice, cmap="gray")
    im1 = axes[0].imshow(pred_slice, cmap="hot", alpha=0.65)
    axes[0].set_title("ProbUNet Entropy")
    axes[0].axis("off")

    axes[1].imshow(img_slice, cmap="gray")
    im2 = axes[1].imshow(gt_slice, cmap="hot", alpha=0.65)
    axes[1].set_title("GT Entropy")
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(
        os.path.join(save_dir, f"{case_name}_{organ_name}_entropy.png"),
        dpi=200,
        bbox_inches="tight",
    )
    plt.close()


# -----------------------------
# Load data
# -----------------------------
test_loader = get_dataloaders(
    root_dir=root_dir, batch_size=batch_size, dataset_type="basePart"
)


# -----------------------------
# Load model
# -----------------------------
model = ProbabilisticUnet3D(
    input_channels=1,
    num_classes=4,
    num_filters=[32, 64, 128, 192],
    latent_dim=6,
    no_convs_fcomb=4,
    beta=5.0,
).to(device)

checkpoint = torch.load(checkpoint_path, map_location=device)
model.load_state_dict(checkpoint["model_state_dict"])

model.eval()

print("Loaded checkpoint:", checkpoint_path)


# -----------------------------
# Evaluation
# -----------------------------
all_results = []
all_probs_p = []
all_targets_p = []

all_probs_u = []
all_targets_u = []

all_probs_r = []
all_targets_r = []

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

        # =====================================================
        # Generate probabilistic samples
        # =====================================================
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

        # =====================================================
        # Calibration metrics (use mean GT)
        # =====================================================
        gt_prostate_mean = gt_prostate.mean(dim=1)
        gt_urethra_mean = gt_urethra.mean(dim=1)
        gt_rectum_mean = gt_rectum.mean(dim=1)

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

        # =====================================================
        # Dice (binary, use mean GT)
        # =====================================================
        pred_prostate_bin = (pred_prostate > threshold).float()
        pred_urethra_bin = (pred_urethra > threshold).float()
        pred_rectum_bin = (pred_rectum > threshold).float()

        gt_prostate_bin = (gt_prostate_mean > threshold).float()
        gt_urethra_bin = (gt_urethra_mean > threshold).float()
        gt_rectum_bin = (gt_rectum_mean > threshold).float()

        for b in range(B):

            case_name = f"case_{case_idx}_batch_{b}"

            img_np = images[b, 0].cpu().numpy()

            # prostate
            plot_case_results(
                img_np,
                gt_prostate_bin[b, 0].cpu().numpy(),
                pred_prostate_bin[b, 0].cpu().numpy(),
                "prostate",
                case_name,
                os.path.join(out_dir, "plots"),
            )

            # urethra
            plot_case_results(
                img_np,
                gt_urethra_bin[b, 0].cpu().numpy(),
                pred_urethra_bin[b, 0].cpu().numpy(),
                "urethra",
                case_name,
                os.path.join(out_dir, "plots"),
            )

            # rectum
            plot_case_results(
                img_np,
                gt_rectum_bin[b, 0].cpu().numpy(),
                pred_rectum_bin[b, 0].cpu().numpy(),
                "rectum",
                case_name,
                os.path.join(out_dir, "plots"),
            )

            plot_entropy_results(
                img_np,
                entropy_pred_prostate[b, 0].cpu().numpy(),
                entropy_gt[b, 0].cpu().numpy(),
                case_name,
                "prostate",
                os.path.join(out_dir, "entropy_plots"),
            )

            plot_entropy_results(
                img_np,
                entropy_pred_urethra[b, 0].cpu().numpy(),
                entropy_map(gt_urethra_mean[b, 0]).cpu().numpy() / np.log(2),
                case_name,
                "urethra",
                os.path.join(out_dir, "entropy_plots"),
            )

            plot_entropy_results(
                img_np,
                entropy_pred_rectum[b, 0].cpu().numpy(),
                entropy_map(gt_rectum_mean[b, 0]).cpu().numpy() / np.log(2),
                case_name,
                "rectum",
                os.path.join(out_dir, "entropy_plots"),
            )

        dice_p = dice_3d(pred_prostate_bin, gt_prostate_bin).item()
        dice_u = dice_3d(pred_urethra_bin, gt_urethra_bin).item()
        dice_r = dice_3d(pred_rectum_bin, gt_rectum_bin).item()

        sd_p = compute_surface_dice(pred_prostate_bin, gt_prostate_bin, 2.0)
        sd_u = compute_surface_dice(pred_urethra_bin, gt_urethra_bin, 1.0)
        sd_r = compute_surface_dice(pred_rectum_bin, gt_rectum_bin, 3.0)

        hd_p = compute_hd(pred_prostate_bin, gt_prostate_bin, spacing)
        hd_u = compute_hd(pred_urethra_bin, gt_urethra_bin, spacing)
        hd_r = compute_hd(pred_rectum_bin, gt_rectum_bin, spacing)

        # =====================================================
        # Distribution metrics
        # =====================================================
        for b in range(B):

            gt_p = gt_prostate[b]
            gt_u = gt_urethra[b]
            gt_r = gt_rectum[b]

            N_p = gt_p.shape[0]
            N_u = gt_u.shape[0]
            N_r = gt_r.shape[0]

            gt_samples_p = [gt_p[g, 0].cpu().numpy() for g in range(N_p)]
            gt_samples_u = [gt_u[g, 0].cpu().numpy() for g in range(N_u)]
            gt_samples_r = [gt_r[g, 0].cpu().numpy() for g in range(N_r)]

            pred_samples_p = []
            pred_samples_u = []
            pred_samples_r = []

            for s in range(num_samples):
                sample = samples[s, b]

                pred_samples_p.append(sample[1].cpu().numpy())
                pred_samples_u.append(sample[2].cpu().numpy())
                pred_samples_r.append(sample[3].cpu().numpy())

            # Distribution metrics
            ged_p = generalized_energy_distance(pred_samples_p, gt_samples_p)
            ged_u = generalized_energy_distance(pred_samples_u, gt_samples_u)
            ged_r = generalized_energy_distance(pred_samples_r, gt_samples_r)

            mmd_p = maximum_mean_discrepancy(pred_samples_p, gt_samples_p)
            mmd_u = maximum_mean_discrepancy(pred_samples_u, gt_samples_u)
            mmd_r = maximum_mean_discrepancy(pred_samples_r, gt_samples_r)

            hm_p = hungarian_matching(pred_samples_p, gt_samples_p)
            hm_u = hungarian_matching(pred_samples_u, gt_samples_u)
            hm_r = hungarian_matching(pred_samples_r, gt_samples_r)

            all_results.append(
                {
                    "case": f"case_{case_idx}_batch_{b}",
                    "dice_prostate": dice_p,
                    "dice_urethra": dice_u,
                    "dice_rectum": dice_r,
                    "ece_prostate": float(ece_p),
                    "ace_prostate": float(ace_p),
                    "ece_urethra": float(ece_u),
                    "ace_urethra": float(ace_u),
                    "ece_rectum": float(ece_r),
                    "ace_rectum": float(ace_r),
                    "ged_prostate": ged_p,
                    "ged_urethra": ged_u,
                    "ged_rectum": ged_r,
                    "mmd_prostate": mmd_p,
                    "mmd_urethra": mmd_u,
                    "mmd_rectum": mmd_r,
                    "hm_prostate": hm_p,
                    "hm_urethra": hm_u,
                    "hm_rectum": hm_r,
                    "NCC_prostate": ncc_prob_p,
                    "NCC_urethra": ncc_prob_u,
                    "NCC_rectum": ncc_prob_r,
                    "hd_prostate": hd_p,
                    "hd_urethra": hd_u,
                    "hd_rectum": hd_r,
                    "surface_dice_prostate": sd_p,
                    "surface_dice_urethra": sd_u,
                    "surface_dice_rectum": sd_r,
                }
            )


# -----------------------------
# Save CSV
# -----------------------------
csv_path = os.path.join(out_dir, "eval_results.csv")

with open(csv_path, "w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "case",
            "dice_prostate",
            "dice_urethra",
            "dice_rectum",
            "ece_prostate",
            "ace_prostate",
            "ece_urethra",
            "ace_urethra",
            "ece_rectum",
            "ace_rectum",
            "ged_prostate",
            "ged_urethra",
            "ged_rectum",
            "mmd_prostate",
            "mmd_urethra",
            "mmd_rectum",
            "hm_prostate",
            "hm_urethra",
            "hm_rectum",
            "NCC_prostate",
            "NCC_urethra",
            "NCC_rectum",
            "hd_prostate",
            "hd_urethra",
            "hd_rectum",
            "surface_dice_prostate",
            "surface_dice_urethra",
            "surface_dice_rectum",
        ],
    )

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

plot_global_reliability(
    stats_p, stats_u, stats_r, os.path.join(out_dir, "global_reliability.png")
)

print("Saved global reliability diagram.")


# -----------------------------
# Print summary
# -----------------------------
dice_p = [r["dice_prostate"] for r in all_results]
dice_u = [r["dice_urethra"] for r in all_results]
dice_r = [r["dice_rectum"] for r in all_results]

print("Cases:", len(all_results))
print("Mean Dice Prostate:", np.mean(dice_p))
print("Mean Dice Urethra:", np.mean(dice_u))
print("Mean Dice Rectum:", np.mean(dice_r))

print("Results saved to:", csv_path)
