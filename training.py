import os
import argparse
import csv
import json
import torch
import torch.optim as optim
from tqdm import tqdm
from dataloaderV2 import get_dataloaders
from probabilisticUNet import ProbabilisticUnet3D


def convert_labels(labels):
    # FIX: channel order from dataloaderV2 is [prostate=ch0, urethra=ch1, rectum=ch2].
    # Variables were previously named in the wrong order (ch1 called "rectum", ch2 called
    # "urethra"), so the prostate exclusion mask removed rectum instead of urethra.
    # Class indices unchanged: 1=prostate, 2=urethra, 3=rectum.
    prostate = labels[:, 0:1] > 0
    urethra = labels[:, 1:2] > 0  # was mistakenly named "rectum"
    rectum = labels[:, 2:3] > 0  # was mistakenly named "urethra"

    prostate = prostate & (~urethra)  # now correctly excludes urethra from prostate

    labels_single = torch.zeros_like(labels[:, 0:1], dtype=torch.long)

    labels_single[prostate] = 1
    labels_single[urethra] = 2
    labels_single[rectum] = 3

    return labels_single


def update_dice_stats(stats, pred, target, class_ids):
    for class_id in class_ids:
        pred_mask = pred == class_id
        target_mask = target == class_id

        stats[class_id]["intersection"] += (pred_mask & target_mask).sum().item()
        stats[class_id]["denominator"] += (
            pred_mask.sum().item() + target_mask.sum().item()
        )


def compute_dice_from_stats(stats, class_id, eps=1e-6):
    intersection = stats[class_id]["intersection"]
    denominator = stats[class_id]["denominator"]
    return (2.0 * intersection + eps) / (denominator + eps)


def append_metrics_row(metrics_path, row, fieldnames):
    file_exists = os.path.exists(metrics_path)

    with open(metrics_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)


if __name__ == "__main__":

    # -------------------------------------------------
    # Arguments
    # -------------------------------------------------
    parser = argparse.ArgumentParser()

    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=15)
    parser.add_argument("--latent", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--run_id", type=str, default=None)
    parser.add_argument("--metrics_dir", type=str, default=None)
    parser.add_argument("--tensorboard_dir", type=str, default=None)

    args = parser.parse_args()

    batch_size = args.batch
    num_epochs = args.epochs
    learning_rate = args.lr
    beta = args.beta
    latent_dim = args.latent
    patience = args.patience
    run_id = args.run_id

    num_workers = 8
    use_amp = False
    grad_clip_max_norm = 1.0

    # root_dir = r"F:\dataset\LundProbe\lund-probe"
    root_dir = "database/LUNDPROBE_TEST"

    # -------------------------------------------------
    # Experiment folder
    # -------------------------------------------------
    exp_name = f"lr{learning_rate}_beta{beta}_latent{latent_dim}"
    checkpoint_dir = os.path.join("checkpoints", exp_name)
    os.makedirs(checkpoint_dir, exist_ok=True)

    metrics_dir = args.metrics_dir or checkpoint_dir
    os.makedirs(metrics_dir, exist_ok=True)

    metrics_path = os.path.join(metrics_dir, f"{exp_name}_metrics.csv")
    best_metrics_path = os.path.join(metrics_dir, f"{exp_name}_best_metrics.json")

    metrics_fieldnames = [
        "run_id",
        "experiment",
        "epoch",
        "lr",
        "beta",
        "latent",
        "train_loss",
        "val_loss",
        "dice_prostate",
        "dice_rectum",
        "dice_urethra",
        "is_best",
        "kl_mean",
        "posterior_mean_mag",
        "posterior_std_mean",
        "prior_mean_mag",
        "prior_std_mean",
    ]

    # -------------------------------------------------
    # Data
    # -------------------------------------------------
    train_loader, val_loader = get_dataloaders(
        root_dir=root_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        dataset_type="basePart",
        min_annotations=1,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # -------------------------------------------------
    # Model
    # -------------------------------------------------
    model = ProbabilisticUnet3D(
        input_channels=1,
        num_classes=4,
        num_filters=[8, 16, 32, 64, 128],
        latent_dim=latent_dim,
        no_convs_fcomb=12,
        beta=beta,
    ).to(device)

    if device.type == "cuda" and use_amp:
        scaler = torch.amp.GradScaler("cuda")
    else:
        scaler = None

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)

    class_names = {
        1: "prostate",
        2: "rectum",
        3: "urethra",
    }

    # -------------------------------------------------
    # Early stopping
    # -------------------------------------------------
    best_val_loss = float("inf")
    epochs_without_improve = 0

    # -------------------------------------------------
    # Training loop
    # -------------------------------------------------
    try:
        for epoch in range(num_epochs):

            # ---------------- TRAIN ----------------
            model.train()
            train_loss = 0.0

            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]")

            for batch in pbar:
                images = batch["image"].to(device, non_blocking=True)
                labels = batch["label"].to(device, non_blocking=True)

                labels_single = convert_labels(labels)

                optimizer.zero_grad(set_to_none=True)

                if scaler:
                    with torch.amp.autocast("cuda"):
                        model.forward(images, labels_single, training=True)
                        loss = model.elbo(labels_single, analytic_kl=True)

                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), grad_clip_max_norm
                    )
                    scaler.step(optimizer)
                    scaler.update()

                else:
                    model.forward(images, labels_single, training=True)
                    loss = model.elbo(labels_single, analytic_kl=True)

                    loss.backward()

                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), grad_clip_max_norm
                    )

                    optimizer.step()

                train_loss += loss.item() * images.size(0)

                pbar.set_postfix(
                    {
                        "loss": f"{loss.item():.4f}",
                        "ce": f"{model.ce_loss.item():.4f}",
                        "dice": f"{model.dice_loss.item():.4f}",
                        "kl": f"{model.kl.item():.4f}",
                    }
                )

            train_loss /= len(train_loader.dataset)
            scheduler.step()

            # ---------------- VALIDATION ----------------
            model.eval()
            val_loss = 0.0

            dice_stats = {
                class_id: {"intersection": 0.0, "denominator": 0.0}
                for class_id in class_names
            }

            with torch.no_grad():

                pbar_val = tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]")

                for batch_idx, batch in enumerate(pbar_val):
                    images = batch["image"].to(device, non_blocking=True)
                    labels = batch["label"].to(device, non_blocking=True)

                    labels_single = convert_labels(labels)

                    model.forward(images, labels_single, training=False)
                    loss = model.elbo(labels_single, analytic_kl=True)
                    logits = model.reconstruct(use_prior_mean=True)

                    val_loss += loss.item() * images.size(0)

                    pred = torch.argmax(logits, dim=1, keepdim=True)

                    # Diagnostic: print predictions on first batch of first epoch
                    if epoch == 0 and batch_idx == 0:
                        pred_probs = torch.softmax(logits, dim=1)
                        print(f"\n{'='*80}")
                        print(f"DIAGNOSTIC OUTPUT (Epoch {epoch+1}, Batch 0)")
                        print(f"{'='*80}")
                        print(f"Logits shape: {logits.shape} (expected [B,C,D,H,W])")
                        print(
                            f"Target shape: {labels_single.shape} (expected [B,D,H,W])"
                        )
                        print(
                            f"Target classes present: {labels_single.unique().tolist()}"
                        )
                        print(
                            f"\nPredicted class probabilities (mean over spatial dims, first sample):"
                        )
                        for c in range(pred_probs.size(1)):
                            prob = pred_probs[0, c].mean().item()
                            print(f"  Class {c}: {prob:.6f}")
                        pred_argmax = torch.argmax(pred_probs[0], dim=0)
                        print(
                            f"\nArgmax predictions in first sample: {pred_argmax.unique().tolist()}"
                        )
                        print(
                            f"Target labels in first sample: {labels_single[0].unique().tolist()}"
                        )
                        print(f"{'='*80}\n")

                    update_dice_stats(
                        dice_stats, pred, labels_single, class_names.keys()
                    )

                    pbar_val.set_postfix(
                        {
                            "loss": f"{loss.item():.4f}",
                            "ce": f"{model.ce_loss.item():.4f}",
                            "dice": f"{model.dice_loss.item():.4f}",
                            "kl": f"{model.kl.item():.4f}",
                        }
                    )

            val_loss /= len(val_loader.dataset)

            dice_per_class = {
                cid: compute_dice_from_stats(dice_stats, cid) for cid in class_names
            }

            # Capture posterior/prior statistics for metrics
            posterior_stats = {}
            with torch.no_grad():
                try:
                    posterior_mean = model.posterior_latent_space.base_dist.loc
                    posterior_scale = model.posterior_latent_space.base_dist.scale
                    prior_mean = model.prior_latent_space.base_dist.loc
                    prior_scale = model.prior_latent_space.base_dist.scale

                    posterior_stats = {
                        "kl_mean": model.kl.item() if hasattr(model, "kl") else 0.0,
                        "posterior_mean_mag": torch.norm(posterior_mean).item(),
                        "posterior_std_mean": torch.mean(posterior_scale).item(),
                        "prior_mean_mag": torch.norm(prior_mean).item(),
                        "prior_std_mean": torch.mean(prior_scale).item(),
                    }
                except Exception as e:
                    posterior_stats = {
                        "kl_mean": 0.0,
                        "posterior_mean_mag": 0.0,
                        "posterior_std_mean": 0.0,
                        "prior_mean_mag": 0.0,
                        "prior_std_mean": 0.0,
                    }

            metrics_row = {
                "run_id": run_id or exp_name,
                "experiment": exp_name,
                "epoch": epoch + 1,
                "lr": learning_rate,
                "beta": beta,
                "latent": latent_dim,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "dice_prostate": dice_per_class[1],
                "dice_rectum": dice_per_class[2],
                "dice_urethra": dice_per_class[3],
                "is_best": False,
                **posterior_stats,
            }

            print(
                f"Epoch {epoch+1}/{num_epochs}, "
                f"Train Loss: {train_loss:.4f}, "
                f"Val Loss: {val_loss:.4f}"
            )

            print(
                f"Dice | "
                f"Prostate: {dice_per_class[1]:.4f}, "
                f"Urethra: {dice_per_class[2]:.4f}, "
                f"Rectum: {dice_per_class[3]:.4f}"
            )

            # -------------------------------------------------
            # Save best model
            # -------------------------------------------------
            if val_loss < best_val_loss:

                best_val_loss = val_loss
                epochs_without_improve = 0
                metrics_row["is_best"] = True

                best_path = os.path.join(checkpoint_dir, "best_model.pth")

                torch.save(
                    {
                        "epoch": epoch + 1,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "train_loss": train_loss,
                        "val_loss": val_loss,
                    },
                    best_path,
                )

                with open(best_metrics_path, "w") as f:
                    json.dump(metrics_row, f, indent=2)

                print("New best model saved.")

            else:
                epochs_without_improve += 1
                print(
                    f"No improvement for " f"{epochs_without_improve}/{patience} epochs"
                )

            append_metrics_row(metrics_path, metrics_row, metrics_fieldnames)

            # -------------------------------------------------
            # Regular checkpoint every 5 epochs
            # -------------------------------------------------
            if (epoch + 1) % 5 == 0:

                checkpoint_path = os.path.join(checkpoint_dir, f"epoch_{epoch+1}.pth")

                torch.save(
                    {
                        "epoch": epoch + 1,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "train_loss": train_loss,
                        "val_loss": val_loss,
                    },
                    checkpoint_path,
                )

            # -------------------------------------------------
            # Early stopping
            # -------------------------------------------------
            if epochs_without_improve >= patience:
                print("Early stopping triggered.")
                break

    finally:
        pass
