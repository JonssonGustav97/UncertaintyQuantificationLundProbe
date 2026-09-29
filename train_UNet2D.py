import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from comet_ml import Experiment
import argparse
import csv
import json
import torch
import torch.optim as optim
from tqdm import tqdm
from monai.networks.nets import UNet
from monai.losses import DiceCELoss


from dataloaderV2_slicewise import get_dataloaders, reconstruct_volumes_and_dice

# -------------------------------------------------
# Label classes (must match preprocess_slices.py)
# 0=background  1=prostate  2=rectum  3=urethra
# -------------------------------------------------

CLASS_NAMES = {1: "prostate", 2: "rectum", 3: "urethra"}


# -------------------------------------------------
# CSV helper
# -------------------------------------------------

def append_metrics_row(path, row, fieldnames):
    exists = os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            w.writeheader()
        w.writerow(row)


# -------------------------------------------------
# Main
# -------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--lr",            type=float, default=2e-4)
    parser.add_argument("--batch",         type=int,   default=16)
    parser.add_argument("--epochs",        type=int,   default=300)
    parser.add_argument("--patience",      type=int,   default=30)
    parser.add_argument("--dropout",       type=float, default=0.3)
    parser.add_argument("--num_res_units", type=int,   default=2)
    parser.add_argument("--channels",      type=str,   default="16,32,64,128,256",
                        help="Comma-separated UNet channel sizes")
    parser.add_argument("--run_id",        type=str,   default=None)
    parser.add_argument("--metrics_dir",   type=str,   default=None)
    parser.add_argument("--data_dir",      type=str,
                        default=r"F:\dataset\LundProbe\preprocessed_slices")
    parser.add_argument("--num_workers",   type=int,   default=4)
    args = parser.parse_args()

    channels = tuple(int(c.strip()) for c in args.channels.split(","))
    strides  = (2,) * (len(channels) - 1)
    ch_str   = "x".join(str(c) for c in channels)

    exp_name = (
        f"unet2d_lr{args.lr}_batch{args.batch}"
        f"_dropout{args.dropout}_res{args.num_res_units}_ch{ch_str}"
    )
    checkpoint_dir = os.path.join("checkpoints_2d", exp_name)
    os.makedirs(checkpoint_dir, exist_ok=True)

    metrics_dir = args.metrics_dir or checkpoint_dir
    os.makedirs(metrics_dir, exist_ok=True)
    metrics_path      = os.path.join(metrics_dir, f"{exp_name}_metrics.csv")
    best_metrics_path = os.path.join(metrics_dir, f"{exp_name}_best_metrics.json")

    # -------------------------------------------------
    # Comet
    # -------------------------------------------------
    experiment = Experiment(
        api_key="***REMOVED***",
        project_name="lundprobe",
        workspace="gurra41",
    )
    print("COMET:", experiment.url)
    experiment.set_name(args.run_id or exp_name)
    experiment.log_parameters({
        "model":         "unet2d",
        "lr":            args.lr,
        "batch":         args.batch,
        "dropout":       args.dropout,
        "num_res_units": args.num_res_units,
        "channels":      args.channels,
        "epochs":        args.epochs,
        "patience":      args.patience,
    })

    # -------------------------------------------------
    # Data
    # -------------------------------------------------
    train_loader, val_loader = get_dataloaders(
        root=args.data_dir,
        batch_size=args.batch,
        num_workers=args.num_workers,
    )
    print(f"Train slices: {len(train_loader.dataset)}  "
          f"Val slices: {len(val_loader.dataset)}  "
          f"Val volumes: {len(val_loader.dataset.volume_gt)}")

    # Volume GT dict used to reconstruct 3D predictions at val time
    volume_gt_dict = val_loader.dataset.volume_gt

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # -------------------------------------------------
    # Model  (spatial_dims=2 for 2D)
    # -------------------------------------------------
    model = UNet(
        spatial_dims=2,
        in_channels=1,
        out_channels=4,           # 0=bg 1=prostate 2=rectum 3=urethra
        channels=channels,
        strides=strides,
        num_res_units=args.num_res_units,
        dropout=args.dropout,
        act="relu",
        norm="batch",
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10, min_lr=1e-7
    )
    criterion = DiceCELoss(
        include_background=False,
        to_onehot_y=True,
        softmax=True,
        reduction="mean",
    )

    fieldnames = [
        "run_id", "experiment", "epoch",
        "lr", "batch", "dropout", "num_res_units", "channels",
        "train_loss", "val_loss",
        "dice_prostate", "dice_rectum", "dice_urethra",
        "is_best",
    ]

    best_val_loss = float("inf")
    no_improve    = 0
    global_step   = 0

    # -------------------------------------------------
    # Training loop
    # -------------------------------------------------
    try:
        for epoch in range(args.epochs):

            # ---- TRAIN ----
            model.train()
            train_loss = 0.0
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs} [Train]")
            for batch in pbar:
                images = batch["image"].to(device, non_blocking=True)  # (B, 1, H, W)
                labels = batch["label"].to(device, non_blocking=True)  # (B, 1, H, W) long

                optimizer.zero_grad(set_to_none=True)
                outputs = model(images)                    # (B, 4, H, W)
                loss    = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                train_loss  += loss.item() * images.size(0)
                experiment.log_metric("train_batch_loss", loss.item(), step=global_step)
                global_step += 1
                pbar.set_postfix({"loss": f"{loss.item():.4f}"})

            train_loss /= len(train_loader.dataset)

            # ---- VAL — collect slice predictions ----
            model.eval()
            val_loss   = 0.0
            pred_slices = []
            meta_list   = []

            with torch.no_grad():
                for batch in tqdm(val_loader, desc=f"Epoch {epoch+1}/{args.epochs} [Val]"):
                    images = batch["image"].to(device, non_blocking=True)
                    labels = batch["label"].to(device, non_blocking=True)

                    outputs = model(images)
                    loss    = criterion(outputs, labels)
                    val_loss += loss.item() * images.size(0)

                    # Argmax → (B, 1, H, W) class predictions
                    preds = torch.argmax(outputs, dim=1, keepdim=True).cpu()

                    for i in range(images.size(0)):
                        pred_slices.append(preds[i])          # (1, H, W)
                        meta_list.append({
                            "volume_id": batch["volume_id"][i],
                            "slice_idx": int(batch["slice_idx"][i]),
                        })

            val_loss /= len(val_loader.dataset)
            scheduler.step(val_loss)

            # ---- Reconstruct 3D volumes and compute volumetric Dice ----
            dice = reconstruct_volumes_and_dice(pred_slices, meta_list, volume_gt_dict)

            experiment.log_metrics({
                "train_loss":    train_loss,
                "val_loss":      val_loss,
                "dice_prostate": dice["prostate"],
                "dice_rectum":   dice["rectum"],
                "dice_urethra":  dice["urethra"],
                "learning_rate": optimizer.param_groups[0]["lr"],
            }, step=epoch)

            row = {
                "run_id":        args.run_id or exp_name,
                "experiment":    exp_name,
                "epoch":         epoch + 1,
                "lr":            args.lr,
                "batch":         args.batch,
                "dropout":       args.dropout,
                "num_res_units": args.num_res_units,
                "channels":      args.channels,
                "train_loss":    train_loss,
                "val_loss":      val_loss,
                "dice_prostate": dice["prostate"],
                "dice_rectum":   dice["rectum"],
                "dice_urethra":  dice["urethra"],
                "is_best":       False,
            }

            print(
                f"Epoch {epoch+1} | Train {train_loss:.4f} | Val {val_loss:.4f} | "
                f"P={dice['prostate']:.4f}  R={dice['rectum']:.4f}  U={dice['urethra']:.4f}"
            )

            # ---- Save best ----
            if val_loss < best_val_loss:
                best_val_loss  = val_loss
                no_improve     = 0
                row["is_best"] = True

                torch.save({
                    "epoch":                epoch + 1,
                    "model_state_dict":     model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss":             val_loss,
                    "dice_prostate":        dice["prostate"],
                    "dice_rectum":          dice["rectum"],
                    "dice_urethra":         dice["urethra"],
                }, os.path.join(checkpoint_dir, "best_model.pth"))

                with open(best_metrics_path, "w") as f:
                    json.dump(row, f, indent=2)

                print("  New best model saved.")
            else:
                no_improve += 1
                print(f"  No improvement {no_improve}/{args.patience}")

            append_metrics_row(metrics_path, row, fieldnames)

            if (epoch + 1) % 5 == 0:
                torch.save({
                    "epoch":            epoch + 1,
                    "model_state_dict": model.state_dict(),
                }, os.path.join(checkpoint_dir, f"epoch_{epoch+1}.pth"))

            if no_improve >= args.patience:
                print("Early stopping.")
                break

    finally:
        experiment.end()
