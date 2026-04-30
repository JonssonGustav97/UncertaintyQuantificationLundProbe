import os
import torch
import numpy as np
from monai.networks.nets import UNet
from monai.metrics import DiceMetric
from monai.transforms import Activations
from ValDataloader import get_dataloaders
from scipy.optimize import linear_sum_assignment
from tqdm import tqdm
import csv
from monai.metrics import HausdorffDistanceMetric, SurfaceDiceMetric
from scipy.spatial.distance import cdist
from TTA import MONAITTAPredictor
import matplotlib.pyplot as plt
# -----------------------------
# Config
# -----------------------------
checkpoint_path = r"C:\Users\Gustav\PycharmProjects\PythonProject\checkpoints_Unet\Unet2\unet_model.pth"
root_dir = r"F:\dataset\LundProbe\lund-probe"
batch_size = 1
threshold = 0.5
num_workers = 4
out_dir = r"C:\Users\Gustav\PycharmProjects\PythonProject\TTA_results"
mc_iterations = 10
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# Helper
# -----------------------------
def enable_dropout(model):
    """Enable dropout layers during inference"""
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.train()

def convert_labels(labels):
    labels_single = torch.zeros_like(labels[:, 0:1])
    labels_single[labels[:, 0:1] > 0] = 1
    labels_single[labels[:, 1:2] > 0] = 2
    labels_single[labels[:, 2:3] > 0] = 3
    return labels_single

# -----------------------------
# Dice
# -----------------------------
def dice_3d(pred, target, eps=1e-6):

    intersection = (pred * target).sum(dim=(1,2,3,4))
    denom = pred.sum(dim=(1,2,3,4)) + target.sum(dim=(1,2,3,4))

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
        include_background=False,
        class_thresholds=[threshold],
        reduction="mean"
    )
    metric(pred, gt)
    return metric.aggregate().item()
def dice_np(a, b, eps=1e-6):

    intersection = np.sum(a * b)
    return (2 * intersection + eps) / (np.sum(a) + np.sum(b) + eps)


def dice_distance(a, b):

    return 1 - dice_np(a, b)

def rbf_kernel(X, Y, sigma=1.0):
    dists = cdist(X, Y, metric='sqeuclidean')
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

        mask = (probs >= bins[i]) & (probs < bins[i+1])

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
    """
    probs   : torch tensor (B,1,H,W,D)
    targets : torch tensor (B,1,H,W,D) or (B,H,W,D)
    """

    if targets.dim() == 4:
        targets = targets.unsqueeze(1)

    probs = probs.reshape(-1).cpu()
    targets = targets.reshape(-1).float().cpu()

    bins = torch.linspace(0, 1, n_bins + 1)

    xs = []
    ys = []

    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (probs >= bins[i]) & (probs <= bins[i+1])
        else:
            mask = (probs >= bins[i]) & (probs < bins[i+1])

        if mask.sum() > 0:
            conf = probs[mask].mean().item()
            acc = targets[mask].mean().item()

            xs.append(conf)
            ys.append(acc)

    return xs, ys


def plot_global_reliability(stats_p, stats_u, stats_r, save_path):

    plt.figure(figsize=(8, 8))

    # perfect calibration
    plt.plot(
        [0, 1],
        [0, 1],
        "--",
        color="black",
        linewidth=2,
        label="Perfect Calibration"
    )

    # prostate
    plt.plot(
        stats_p[0],
        stats_p[1],
        marker="o",
        linewidth=2,
        label="Prostate"
    )

    # urethra
    plt.plot(
        stats_u[0],
        stats_u[1],
        marker="s",
        linewidth=2,
        label="Urethra"
    )

    # rectum
    plt.plot(
        stats_r[0],
        stats_r[1],
        marker="^",
        linewidth=2,
        label="Rectum"
    )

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
    d_ss = np.mean([
        dice_distance(preds[i], preds[j])
        for i in range(len(preds))
        for j in range(len(preds))
        if i != j
    ])
    d_yy = np.mean([
        dice_distance(gts[i], gts[j])
        for i in range(len(gts))
        for j in range(len(gts))
        if i != j
    ])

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

    dists = cdist(X_flat, Y_flat, 'sqeuclidean')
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

def plot_tta_slices(samples, title, case_id, class_name):
    """
    samples: list of 3D numpy arrays [TTA samples]
    """
    n = len(samples)

    # pick middle slice in z
    z = samples[0].shape[-1] // 2

    cols = min(n, 6)
    plt.figure(figsize=(15, 3))

    for i in range(cols):
        plt.subplot(1, cols, i + 1)
        plt.imshow(samples[i][:, :, z], cmap="gray")
        plt.axis("off")
        plt.title(f"T{i}")

    plt.suptitle(f"{title} | {class_name} | {case_id}")
    plt.tight_layout()
    plt.show()

# -----------------------------
# Load model
# -----------------------------
model = UNet(
    spatial_dims=3,
    in_channels=1,
    out_channels=4,
    channels=(16, 32, 64, 128, 256),
    strides=(2, 2, 2, 2),
    num_res_units=3,
    dropout=0.3,
    act="relu",
    norm="batch",
)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

with torch.serialization.safe_globals([UNet]):
    model = torch.load(checkpoint_path, map_location=device, weights_only=False)

model.eval()
predictor = MONAITTAPredictor(model, device=device)

softmax = Activations(softmax=True, dim=1)

# -----------------------------
# Load data
# -----------------------------
test_loader = get_dataloaders(
    root_dir=root_dir,
    batch_size=batch_size,
    dataset_type="basePart"
)

dice_metric = DiceMetric(include_background=False, reduction="mean")

os.makedirs(out_dir, exist_ok=True)

all_probs_p = []
all_targets_p = []

all_probs_u = []
all_targets_u = []

all_probs_r = []
all_targets_r = []
all_results = []


for case_idx, batch_data in enumerate(tqdm(test_loader, desc="Evaluating")):
    inputs = batch_data["image"].to(device)
    meta = batch_data["image"].meta
    pixdim = meta["pixdim"]
    spacing = pixdim[0, 1:4].cpu().numpy().astype(np.float32)
    gt_prostate = batch_data["prostate"].to(device)
    gt_urethra = batch_data["urethra"].to(device)
    gt_prostate = gt_prostate - gt_urethra
    gt_rectum = batch_data["rectum"].to(device)
    input_tensor = inputs.clone()
    B = inputs.shape[0]
    with torch.no_grad():
        tta_preds = predictor.predict(input_tensor)

    tta_preds = torch.from_numpy(np.stack(tta_preds, axis=0)).to(device)

    mean_pred = tta_preds.mean(dim=0)

    pred_prostate = mean_pred[:, 1:2]
    pred_urethra = mean_pred[:, 2:3]
    pred_rectum = mean_pred[:, 3:4]

    gt_prostate_mean = gt_prostate.mean(dim=1, keepdim=False)
    gt_urethra_mean = gt_urethra.mean(dim=1, keepdim=False)
    gt_rectum_mean = gt_rectum.mean(dim=1, keepdim=False)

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

    sd_p = compute_surface_dice(pred_prostate_bin, gt_prostate_bin, 2.0)
    sd_u = compute_surface_dice(pred_urethra_bin, gt_urethra_bin, 1.0)
    sd_r = compute_surface_dice(pred_rectum_bin, gt_rectum_bin, 3.0)

    hd_p = compute_hd(pred_prostate_bin, gt_prostate_bin, spacing)
    hd_u = compute_hd(pred_urethra_bin, gt_urethra_bin, spacing)
    hd_r = compute_hd(pred_rectum_bin, gt_rectum_bin, spacing)

    dice_p = dice_3d(pred_prostate_bin, gt_prostate_bin).item()
    dice_u = dice_3d(pred_urethra_bin, gt_urethra_bin).item()
    dice_r = dice_3d(pred_rectum_bin, gt_rectum_bin).item()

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

        for s in range(tta_preds.shape[0]):
            sample = tta_preds[s, b]

            pred_samples_p.append(sample[1].cpu().numpy())
            pred_samples_u.append(sample[2].cpu().numpy())
            pred_samples_r.append(sample[3].cpu().numpy())

        if case_idx < 2:
            plot_tta_slices(pred_samples_p, "TTA Prostate", case_idx, "prostate")
            plot_tta_slices(pred_samples_u, "TTA Urethra", case_idx, "urethra")
            plot_tta_slices(pred_samples_r, "TTA Rectum", case_idx, "rectum")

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

        all_results.append({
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
        })


# -----------------------------
# Save CSV
# -----------------------------
csv_path = os.path.join(out_dir,"eval_results.csv")

with open(csv_path,"w",newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "case",

            "dice_prostate","dice_urethra","dice_rectum",
            "ece_prostate", "ace_prostate",
            "ece_urethra", "ace_urethra",
            "ece_rectum", "ace_rectum",
            "ged_prostate","ged_urethra","ged_rectum",
            "mmd_prostate","mmd_urethra","mmd_rectum",
            "hm_prostate","hm_urethra","hm_rectum",
            "NCC_prostate","NCC_urethra","NCC_rectum",
            "hd_prostate", "hd_urethra", "hd_rectum",
            "surface_dice_prostate", "surface_dice_urethra", "surface_dice_rectum",
        ]
    )

    writer.writeheader()
    writer.writerows(all_results)

all_probs_p = torch.cat(all_probs_p, dim=0)
all_targets_p = torch.cat(all_targets_p, dim=0)

all_probs_u = torch.cat(all_probs_u, dim=0)
all_targets_u = torch.cat(all_targets_u, dim=0)

all_probs_r = torch.cat(all_probs_r, dim=0)
all_targets_r = torch.cat(all_targets_r, dim=0)

stats_p = reliability_bins(all_probs_p, all_targets_p, n_bins=15)
stats_u = reliability_bins(all_probs_u, all_targets_u, n_bins=15)
stats_r = reliability_bins(all_probs_r, all_targets_r, n_bins=15)

plot_global_reliability(
    stats_p,
    stats_u,
    stats_r,
    os.path.join(out_dir, "global_reliability.png")
)

print("Saved reliability diagram:",
      os.path.join(out_dir, "global_reliability.png"))

# -----------------------------
# Print summary
# -----------------------------
dice_p = [r["dice_prostate"] for r in all_results]
dice_u = [r["dice_urethra"] for r in all_results]
dice_r = [r["dice_rectum"] for r in all_results]

print("Cases:",len(all_results))
print("Mean Dice Prostate:",np.mean(dice_p))
print("Mean Dice Urethra:",np.mean(dice_u))
print("Mean Dice Rectum:",np.mean(dice_r))

print("Results saved to:",csv_path)