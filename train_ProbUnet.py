import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse
import csv
import json
import torch
import torch.optim as optim
from engine.dataloaderV2 import get_dataloaders
from engine.probabilisticUNet import ProbabilisticUnet3D
from engine.label_utils import convert_labels

try:
    from comet_ml import Experiment as CometExperiment
    _COMET_AVAILABLE = True
except ImportError:
    _COMET_AVAILABLE = False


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

    parser = argparse.ArgumentParser()
    # parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--latent", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--run_id", type=str, default=None)
    parser.add_argument("--metrics_dir", type=str, default=None)
    parser.add_argument("--tensorboard_dir", type=str, default=None)
    parser.add_argument("--root_dir", type=str, default="database/LundProbe/lund-probe")
    parser.add_argument("--loss", type=str, default="focal_tversky",
                        choices=["focal_tversky", "dice_ce"])
    parser.add_argument("--is_comet", type=int, default=0, choices=[0, 1])
    args = parser.parse_args()

    batch_size = args.batch
    num_epochs = args.epochs
    learning_rate = args.lr
    beta = args.beta
    latent_dim = args.latent
    patience = args.patience
    run_id = args.run_id
    root_dir = args.root_dir
    loss_fn_name = args.loss

    num_workers = 8
    use_amp = False
    grad_clip_max_norm = 1.0

    exp_name = f"lr{learning_rate}_beta{beta}_latent{latent_dim}_{loss_fn_name}"
    checkpoint_dir = os.path.join("database/checkpoints", exp_name)
    os.makedirs(checkpoint_dir, exist_ok=True)

    class _Tee:
        def __init__(self, *files):
            self.files = files
        def write(self, obj):
            for f in self.files:
                f.write(obj)
                f.flush()
        def flush(self):
            for f in self.files:
                f.flush()

    _log_file = open(os.path.join(checkpoint_dir, f"{exp_name}_train.log"), "a")
    sys.stdout = _Tee(sys.__stdout__, _log_file)

    comet_project = "deal241-uncertainty"
    comet_workspace = "vuhoangminh"
    if args.is_comet and _COMET_AVAILABLE:
        comet_api_key = os.environ.get("COMET_API_KEY", "")
        experiment = CometExperiment(
            api_key=comet_api_key,
            project_name=comet_project,
            workspace=comet_workspace,
        )
        experiment.set_name(exp_name)
        experiment.log_parameters({
            "lr": learning_rate,
            "beta": beta,
            "latent_dim": latent_dim,
            "loss_fn": loss_fn_name,
            "epochs": num_epochs,
            "batch_size": batch_size,
            "patience": patience,
        })
    else:
        experiment = None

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

    train_loader, val_loader = get_dataloaders(
        root_dir=root_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        dataset_type="basePart",
        min_annotations=1,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ProbabilisticUnet3D(
        input_channels=1,
        num_classes=4,
        num_filters=[8, 16, 32, 64, 128],
        latent_dim=latent_dim,
        no_convs_fcomb=12,
        beta=beta,
        loss=loss_fn_name,
    ).to(device)

    if device.type == "cuda" and use_amp:
        scaler = torch.amp.GradScaler("cuda")
    else:
        scaler = None

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)

    class_names = {1: "prostate", 2: "rectum", 3: "urethra"}

    best_val_loss = float("inf")
    epochs_without_improve = 0

    try:
        for epoch in range(num_epochs):

            model.train()
            train_loss = 0.0
            print(f"\nEpoch {epoch+1}/{num_epochs} [Train]")

            for step, batch in enumerate(train_loader):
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

                with torch.no_grad():
                    logits_train = model.reconstruct(use_prior_mean=True)
                    pred_train = torch.argmax(logits_train, dim=1, keepdim=True)
                    step_dice_stats = {
                        class_id: {"intersection": 0.0, "denominator": 0.0}
                        for class_id in class_names
                    }
                    update_dice_stats(
                        step_dice_stats, pred_train, labels_single, class_names.keys()
                    )
                    step_dice = {
                        class_id: compute_dice_from_stats(step_dice_stats, class_id)
                        for class_id in class_names
                    }

                train_loss += loss.item() * images.size(0)
                print(
                    f"  Step {step+1}/{len(train_loader)} | "
                    f"loss={loss.item():.4f} ce={model.ce_loss.item():.4f} "
                    f"dice={model.dice_loss.item():.4f} kl={model.kl.item():.4f} | "
                    f"Prostate={step_dice[1]:.4f} Urethra={step_dice[2]:.4f} Rectum={step_dice[3]:.4f}"
                )

            train_loss /= len(train_loader.dataset)
            scheduler.step()

            model.eval()
            val_loss = 0.0
            dice_stats = {
                class_id: {"intersection": 0.0, "denominator": 0.0}
                for class_id in class_names
            }

            print(f"Epoch {epoch+1}/{num_epochs} [Val]")
            with torch.no_grad():
                for batch_idx, batch in enumerate(val_loader):
                    images = batch["image"].to(device, non_blocking=True)
                    labels = batch["label"].to(device, non_blocking=True)
                    labels_single = convert_labels(labels)

                    model.forward(images, labels_single, training=False)
                    loss = model.elbo(labels_single, analytic_kl=True)
                    logits = model.reconstruct(use_prior_mean=True)

                    val_loss += loss.item() * images.size(0)
                    pred = torch.argmax(logits, dim=1, keepdim=True)

                    if epoch == 0 and batch_idx == 0:
                        pred_probs = torch.softmax(logits, dim=1)
                        print(f"\n{'='*80}")
                        print(f"DIAGNOSTIC OUTPUT (Epoch {epoch+1}, Batch 0)")
                        print(f"{'='*80}")
                        print(f"Logits shape: {logits.shape}")
                        print(
                            f"Target classes present: {labels_single.unique().tolist()}"
                        )
                        for c in range(pred_probs.size(1)):
                            print(f"  Class {c}: {pred_probs[0, c].mean().item():.6f}")
                        pred_argmax = torch.argmax(pred_probs[0], dim=0)
                        print(f"Argmax predictions: {pred_argmax.unique().tolist()}")
                        print(f"{'='*80}\n")

                    update_dice_stats(
                        dice_stats, pred, labels_single, class_names.keys()
                    )
                    step_dice_val = {
                        class_id: compute_dice_from_stats(dice_stats, class_id)
                        for class_id in class_names
                    }
                    print(
                        f"  Step {batch_idx+1}/{len(val_loader)} | "
                        f"loss={loss.item():.4f} ce={model.ce_loss.item():.4f} "
                        f"dice={model.dice_loss.item():.4f} kl={model.kl.item():.4f} | "
                        f"Prostate={step_dice_val[1]:.4f} Urethra={step_dice_val[2]:.4f} Rectum={step_dice_val[3]:.4f}"
                    )

            val_loss /= len(val_loader.dataset)
            dice_per_class = {
                cid: compute_dice_from_stats(dice_stats, cid) for cid in class_names
            }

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
                except Exception:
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
                f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}"
            )
            print(
                f"Dice | Prostate: {dice_per_class[1]:.4f}, "
                f"Urethra: {dice_per_class[2]:.4f}, "
                f"Rectum: {dice_per_class[3]:.4f}"
            )

            if experiment is not None:
                experiment.log_metrics(
                    {
                        "train_loss": train_loss,
                        "val_loss": val_loss,
                        "dice_prostate": dice_per_class[1],
                        "dice_urethra": dice_per_class[3],
                        "dice_rectum": dice_per_class[2],
                        **posterior_stats,
                    },
                    epoch=epoch + 1,
                )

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
                print(f"No improvement for {epochs_without_improve}/{patience} epochs")

            append_metrics_row(metrics_path, metrics_row, metrics_fieldnames)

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

            if epochs_without_improve >= patience:
                print("Early stopping triggered.")
                break

    finally:
        if experiment is not None:
            experiment.end()
