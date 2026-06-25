import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse
import csv
import json
import torch
import torch.optim as optim
from tqdm import tqdm
from dataloaderV2 import get_dataloaders
from PrbobabilisticUnet_Binary import ProbabilisticUnet3DBinary
from comet_ml import Experiment


def append_metrics_row(metrics_path, row, fieldnames):
    file_exists = os.path.exists(metrics_path)
    with open(metrics_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--organ",           type=str,   default="urethra",
                        choices=["prostate", "urethra", "rectum"])
    parser.add_argument("--lr",              type=float, default=1e-4)
    parser.add_argument("--beta",            type=float, default=1.0)
    parser.add_argument("--latent",          type=int,   default=12)
    parser.add_argument("--free_bits",       type=float, default=0.25,
                        help="Min nats/latent-dim before KL stops being penalised "
                             "(prevents posterior collapse).")
    parser.add_argument("--epochs",          type=int,   default=500)
    parser.add_argument("--batch",           type=int,   default=1)
    parser.add_argument("--patience",        type=int,   default=30)
    parser.add_argument("--run_id",          type=str,   default=None)
    parser.add_argument("--metrics_dir",     type=str,   default=None)
    parser.add_argument("--tensorboard_dir", type=str,   default=None)
    parser.add_argument("--root_dir",        type=str,
                        default=r"F:\dataset\LundProbe\lund-probe")

    args = parser.parse_args()

    organ         = args.organ
    batch_size    = args.batch
    num_epochs    = args.epochs
    learning_rate = args.lr
    beta          = args.beta
    latent_dim    = args.latent
    free_bits     = args.free_bits
    patience      = args.patience
    run_id        = args.run_id

    num_workers        = 8
    use_amp            = False
    grad_clip_max_norm = 1.0

    root_dir = args.root_dir

    exp_name       = f"{organ}_lr{learning_rate}_beta{beta}_latent{latent_dim}"
    checkpoint_dir = os.path.join("checkpoints", exp_name)
    os.makedirs(checkpoint_dir, exist_ok=True)

    experiment = Experiment(
        api_key=os.getenv("COMET_API_KEY"),
        project_name=os.getenv("COMET_PROJECT_NAME"),
        workspace=os.getenv("COMET_WORKSPACE"),
    )
    print("COMET:", experiment.url)

    experiment.set_name(run_id or exp_name)
    experiment.log_parameters({
        "organ":         organ,
        "learning_rate": learning_rate,
        "beta":          beta,
        "latent_dim":    latent_dim,
        "free_bits":     free_bits,
        "batch_size":    batch_size,
        "epochs":        num_epochs,
        "patience":      patience,
        "scheduler_factor":  0.5,
        "scheduler_patience": 10,
    })

    metrics_dir = args.metrics_dir or checkpoint_dir
    os.makedirs(metrics_dir, exist_ok=True)
    metrics_path      = os.path.join(metrics_dir, f"{exp_name}_metrics.csv")
    best_metrics_path = os.path.join(metrics_dir, f"{exp_name}_best_metrics.json")

    metrics_fieldnames = [
        "run_id", "experiment", "organ", "epoch",
        "lr", "beta", "latent",
        "train_loss", "val_loss", "val_dice", "is_best",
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
        target_class=organ,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # -------------------------------------------------
    # Model
    # -------------------------------------------------
    model = ProbabilisticUnet3DBinary(
        input_channels=1,
        num_classes=2,
        num_filters=[8, 16, 32, 64, 128],
        latent_dim=latent_dim,
        no_convs_fcomb=12,
        beta=beta,
        pos_weight=10.0,
        free_bits=free_bits,
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10, min_lr=1e-7
    )

    best_val_loss          = float("inf")
    epochs_without_improve = 0
    global_step            = 0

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
                labels = batch["label"].to(device, non_blocking=True).long()

                optimizer.zero_grad(set_to_none=True)

                model.forward(images, labels, training=True)
                loss = model.elbo(labels)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_max_norm)
                optimizer.step()

                experiment.log_metrics({
                    "train_batch_loss":     loss.item(),
                    "train_kl":             model.kl.item(),
                    "train_reconstruction": model.reconstruction_loss.item(),
                }, step=global_step)

                global_step += 1
                train_loss  += loss.item() * images.size(0)

                pbar.set_postfix({
                    "loss":  f"{loss.item():.4f}",
                    "kl":    f"{model.kl.item():.4f}",
                    "recon": f"{model.reconstruction_loss.item():.4f}",
                })

            train_loss /= len(train_loader.dataset)

            # ---------------- VALIDATION ----------------
            model.eval()
            val_loss          = 0.0
            dice_intersection = 0.0
            dice_denominator  = 0.0

            with torch.no_grad():
                pbar_val = tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]")
                for batch in pbar_val:
                    images = batch["image"].to(device, non_blocking=True)
                    labels = batch["label"].to(device, non_blocking=True).long()

                    model.forward(images, labels, training=True)
                    loss      = model.elbo(labels)
                    val_loss += loss.item() * images.size(0)

                    model.forward(images, segm=None, training=False)
                    sample_preds = torch.stack([
                        torch.softmax(model.sample(), dim=1)
                        for _ in range(8)
                    ], dim=0).mean(dim=0)

                    pred = (torch.argmax(sample_preds, dim=1, keepdim=True) == 1).long()

                    dice_intersection += (pred * labels).sum().item()
                    dice_denominator  += (pred.sum() + labels.sum()).item()

                    pbar_val.set_postfix({
                        "loss":  f"{loss.item():.4f}",
                        "kl":    f"{model.kl.item():.4f}",
                        "recon": f"{model.reconstruction_loss.item():.4f}",
                    })

            val_loss /= len(val_loader.dataset)
            scheduler.step(val_loss)

            eps      = 1e-6
            val_dice = (2.0 * dice_intersection + eps) / (dice_denominator + eps)

            experiment.log_metrics({
                "train_loss":   train_loss,
                "val_loss":     val_loss,
                "val_dice":     val_dice,
                "learning_rate": optimizer.param_groups[0]["lr"],
            }, step=epoch)

            metrics_row = {
                "run_id":     run_id or exp_name,
                "experiment": exp_name,
                "organ":      organ,
                "epoch":      epoch + 1,
                "lr":         learning_rate,
                "beta":       beta,
                "latent":     latent_dim,
                "train_loss": train_loss,
                "val_loss":   val_loss,
                "val_dice":   val_dice,
                "is_best":    False,
            }

            print(
                f"Epoch {epoch+1} | "
                f"Train {train_loss:.4f} | "
                f"Val {val_loss:.4f} | "
                f"Dice {val_dice:.4f}"
            )

            # -------------------------------------------------
            # Save best model
            # -------------------------------------------------
            if val_loss < best_val_loss:
                best_val_loss          = val_loss
                epochs_without_improve = 0
                metrics_row["is_best"] = True

                torch.save({
                    "epoch":                epoch + 1,
                    "organ":                organ,
                    "model_state_dict":     model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "train_loss":           train_loss,
                    "val_loss":             val_loss,
                    "val_dice":             val_dice,
                }, os.path.join(checkpoint_dir, "best_model.pth"))

                with open(best_metrics_path, "w") as f:
                    json.dump(metrics_row, f, indent=2)

                print("New best model saved.")

            else:
                epochs_without_improve += 1
                print(
                    f"No improvement for "
                    f"{epochs_without_improve}/{patience} epochs"
                )

            append_metrics_row(metrics_path, metrics_row, metrics_fieldnames)

            # -------------------------------------------------
            # Regular checkpoint every 5 epochs
            # -------------------------------------------------
            if (epoch + 1) % 5 == 0:
                torch.save({
                    "epoch":                epoch + 1,
                    "model_state_dict":     model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "train_loss":           train_loss,
                    "val_loss":             val_loss,
                }, os.path.join(checkpoint_dir, f"epoch_{epoch+1}.pth"))

            # -------------------------------------------------
            # Early stopping
            # -------------------------------------------------
            if epochs_without_improve >= patience:
                print("Early stopping triggered.")
                break

    finally:
        experiment.end()
