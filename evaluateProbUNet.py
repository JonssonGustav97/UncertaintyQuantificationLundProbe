import os
import torch
import numpy as np
import csv
import matplotlib.pyplot as plt
from tqdm import tqdm

from dataloader import get_dataloaders
from probabilisticUNet import ProbabilisticUnet3D


# -----------------------------
# Settings
# -----------------------------
checkpoint_path = "checkpoints/probunet3d_epoch_500.pth"
root_dir = r"F:/dataset/LundProbe/lund-probe"

num_samples = 8
threshold = 0.5
batch_size = 1

out_dir = "probunet3d_results"
os.makedirs(out_dir, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -----------------------------
# Dice
# -----------------------------
def dice_3d(pred, target, eps=1e-6):

    intersection = (pred * target).sum(dim=(1,2,3,4))
    denom = pred.sum(dim=(1,2,3,4)) + target.sum(dim=(1,2,3,4))

    return (2 * intersection + eps) / (denom + eps)


# -----------------------------
# Auto zoom helper
# -----------------------------
def crop_to_body(img, margin=20):

    mask = img > np.percentile(img, 5)
    coords = np.argwhere(mask)

    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0)

    y0 = max(y0 - margin, 0)
    x0 = max(x0 - margin, 0)
    y1 = min(y1 + margin, img.shape[0])
    x1 = min(x1 + margin, img.shape[1])

    return y0, y1, x0, x1


# -----------------------------
# Load data
# -----------------------------
test_loader = get_dataloaders(
    root_dir=root_dir,
    batch_size=batch_size,
    dataset_type="extendedPart"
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
    beta=5.0
).to(device)

checkpoint = torch.load(checkpoint_path, map_location=device)
model.load_state_dict(checkpoint["model_state_dict"])

model.eval()

print("Loaded checkpoint:", checkpoint_path)


# -----------------------------
# Evaluation
# -----------------------------
all_results = []
case_idx = 0

with torch.no_grad():

    for batch in tqdm(test_loader, desc="Evaluating"):

        images = batch["image"].to(device)
        labels = batch["label"].to(device)

        B,C,H,W,D = images.shape

        gt_prostate = labels[:,0:1]
        gt_urethra = labels[:,1:2]
        gt_rectum = labels[:,2:3]

        samples = []

        for _ in range(num_samples):

            model.forward(images, None, training=False)
            logits = model.sample(testing=True)
            probs = torch.softmax(logits, dim=1)
            samples.append(probs)

        samples = torch.stack(samples)
        mean_prob = torch.mean(samples, dim=0)

        pred_prostate = mean_prob[:,1:2]
        pred_urethra = mean_prob[:,2:3]
        pred_rectum = mean_prob[:,3:4]


        pred_prostate_bin = (pred_prostate > threshold).float()
        pred_urethra_bin = (pred_urethra > threshold).float()
        pred_rectum_bin = (pred_rectum > threshold).float()

        gt_prostate_bin = (gt_prostate > threshold).float()
        gt_urethra_bin = (gt_urethra > threshold).float()
        gt_rectum_bin = (gt_rectum > threshold).float()

        dice_p = dice_3d(pred_prostate_bin, gt_prostate_bin).cpu().numpy().tolist()
        dice_u = dice_3d(pred_urethra_bin, gt_urethra_bin).cpu().numpy().tolist()
        dice_r = dice_3d(pred_rectum_bin, gt_rectum_bin).cpu().numpy().tolist()


        for b in range(B):

            all_results.append({
                "case": f"case_{case_idx}",
                "dice_prostate": dice_p[b],
                "dice_urethra": dice_u[b],
                "dice_rectum": dice_r[b],
            })


            if case_idx % 5 == 0:

                mid_slice = D // 2

                img = images[b,0,:,:,mid_slice].cpu().numpy()

                gt_p = gt_prostate[b,0,:,:,mid_slice].cpu().numpy()
                gt_u = gt_urethra[b,0,:,:,mid_slice].cpu().numpy()
                gt_r = gt_rectum[b,0,:,:,mid_slice].cpu().numpy()

                prob_p = pred_prostate[b,0,:,:,mid_slice].cpu().numpy()
                prob_u = pred_urethra[b,0,:,:,mid_slice].cpu().numpy()
                prob_r = pred_rectum[b,0,:,:,mid_slice].cpu().numpy()


                # Auto zoom
                y0,y1,x0,x1 = crop_to_body(img)

                img = img[y0:y1,x0:x1]
                gt_p = gt_p[y0:y1,x0:x1]
                gt_u = gt_u[y0:y1,x0:x1]
                gt_r = gt_r[y0:y1,x0:x1]

                prob_p = prob_p[y0:y1,x0:x1]
                prob_u = prob_u[y0:y1,x0:x1]
                prob_r = prob_r[y0:y1,x0:x1]

                fig, axes = plt.subplots(2, 3, figsize=(14, 8))

                # ---- GT ----
                axes[0, 0].imshow(img, cmap="gray")
                im0 = axes[0, 0].imshow(gt_p, cmap="jet", alpha=0.6, vmin=0, vmax=1)
                axes[0, 0].set_title("GT Prostate")
                plt.colorbar(im0, ax=axes[0, 0])

                axes[0, 1].imshow(img, cmap="gray")
                im1 = axes[0, 1].imshow(gt_u, cmap="jet", alpha=0.6, vmin=0, vmax=1)
                axes[0, 1].set_title("GT Urethra")
                plt.colorbar(im1, ax=axes[0, 1])

                axes[0, 2].imshow(img, cmap="gray")
                im2 = axes[0, 2].imshow(gt_r, cmap="jet", alpha=0.6, vmin=0, vmax=1)
                axes[0, 2].set_title("GT Rectum")
                plt.colorbar(im2, ax=axes[0, 2])

                axes[1, 0].imshow(img, cmap="gray")
                im3 = axes[1, 0].imshow(prob_p, cmap="jet", alpha=0.6, vmin=0, vmax=1)
                axes[1, 0].set_title("Pred Prostate (prob)")
                plt.colorbar(im3, ax=axes[1, 0])

                axes[1, 1].imshow(img, cmap="gray")
                im4 = axes[1, 1].imshow(prob_u, cmap="jet", alpha=0.6, vmin=0, vmax=1)
                axes[1, 1].set_title("Pred Urethra (prob)")
                plt.colorbar(im4, ax=axes[1, 1])

                axes[1, 2].imshow(img, cmap="gray")
                im5 = axes[1, 2].imshow(prob_r, cmap="jet", alpha=0.6, vmin=0, vmax=1)
                axes[1, 2].set_title("Pred Rectum (prob)")
                plt.colorbar(im5, ax=axes[1, 2])

                for ax in axes.flat:
                    ax.axis("off")

                plt.tight_layout()

                plt.savefig(
                    os.path.join(out_dir,f"overlay_case_{case_idx}.png"),
                    bbox_inches="tight"
                )

                plt.close()


            case_idx += 1


# -----------------------------
# Save CSV
# -----------------------------
csv_path = os.path.join(out_dir,"eval_results.csv")

with open(csv_path,"w",newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=["case","dice_prostate","dice_urethra","dice_rectum"]
    )

    writer.writeheader()
    writer.writerows(all_results)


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