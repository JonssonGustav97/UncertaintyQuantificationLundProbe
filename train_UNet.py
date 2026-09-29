import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import csv
import json
import torch
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm
from monai.networks.nets import UNet
from comet_ml import Experiment

import dataloaderV2
import dataloader_crop


# -------------------------------------------------
# Padded forward pass
# -------------------------------------------------

def forward_padded(model, x, multiple):
    """Zero-pad every spatial dim of x up to a multiple of `multiple`, run the
    model and crop the output back. The UNet halves each dim once per stride,
    so e.g. 88 slices can't go through a 4-stride UNet as is; the padding is
    removed again so loss and predictions only see real voxels."""
    spatial = x.shape[2:]
    pads    = [(-s) % multiple for s in spatial]
    if not any(pads):
        return model(x)
    # F.pad takes (last_dim_before, last_dim_after, ..., first_dim_before, ...)
    pad_arg = []
    for p in reversed(pads):
        pad_arg += [p // 2, p - p // 2]
    out = model(F.pad(x, pad_arg))
    idx = [slice(None), slice(None)] + [
        slice(p // 2, p // 2 + s) for p, s in zip(pads, spatial)
    ]
    return out[tuple(idx)]


# -------------------------------------------------
# Label conversion  (matches train_multiclass_ProbUnet.py)
# 0=background  1=prostate (minus urethra)  2=rectum  3=urethra
# -------------------------------------------------

def convert_labels(labels):
    """
    Input : (B, 3, H, W, D) float  — channels [prostate, urethra, rectum]
    Output: (B, 1, H, W, D) long   — 0=bg 1=prostate 2=rectum 3=urethra
    Prostate channel has urethra voxels carved out before assignment.
    """
    prostate = labels[:, 0:1] > 0
    urethra  = labels[:, 1:2] > 0
    rectum   = labels[:, 2:3] > 0

    prostate = prostate & (~urethra)   # prostate = prostate - urethra

    out = torch.zeros_like(labels[:, 0:1], dtype=torch.long)
    out[prostate] = 1
    out[rectum]   = 2
    out[urethra]  = 3
    return out


# -------------------------------------------------
# Dice helpers
# -------------------------------------------------

CLASS_IDS  = {1: "prostate", 2: "rectum", 3: "urethra"}


def update_dice_stats(stats, pred, target):
    for cid in CLASS_IDS:
        pm = (pred == cid)
        tm = (target == cid)
        stats[cid]["intersection"] += (pm & tm).sum().item()
        stats[cid]["denominator"]  += pm.sum().item() + tm.sum().item()


def dice_from_stats(stats, eps=1e-6):
    return {
        name: (2.0 * stats[cid]["intersection"] + eps) / (stats[cid]["denominator"] + eps)
        for cid, name in CLASS_IDS.items()
    }


def empty_stats():
    return {cid: {"intersection": 0.0, "denominator": 0.0} for cid in CLASS_IDS}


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
    parser.add_argument("--batch",         type=int,   default=2)
    parser.add_argument("--epochs",        type=int,   default=500)
    parser.add_argument("--patience",      type=int,   default=30)
    parser.add_argument("--dropout",       type=float, default=0.3)
    parser.add_argument("--num_res_units", type=int,   default=2)
    parser.add_argument("--channels",      type=str,   default="16,32,64,128,256",
                        help="Comma-separated UNet channel sizes, e.g. 16,32,64,128,256")
    parser.add_argument("--run_id",        type=str,   default=None)
    parser.add_argument("--metrics_dir",   type=str,   default=None)
    parser.add_argument("--root_dir",      type=str,
                        default=r"F:\dataset\LundProbe\lund-probe")
    parser.add_argument("--data",          type=str,   default="resize",
                        choices=["resize", "crop"],
                        help="resize: dataloaderV2, volumes resampled to 256x256x64. "
                             "crop: dataloader_crop, resampled to 1x1x2.5 mm and "
                             "centre-cropped to 256x256x64.")
    args = parser.parse_args()

    channels = tuple(int(c.strip()) for c in args.channels.split(","))
    strides  = (2,) * (len(channels) - 1)
    ch_str   = "x".join(str(c) for c in channels)
    # Every spatial dim must survive len(strides) halvings.
    pad_multiple = 2 ** len(strides)

    get_dataloaders = (dataloader_crop if args.data == "crop"
                       else dataloaderV2).get_dataloaders

    exp_name = (
        f"unet{'_crop' if args.data == 'crop' else ''}"
        f"_lr{args.lr}_batch{args.batch}"
        f"_dropout{args.dropout}_res{args.num_res_units}_ch{ch_str}"
        f"_ce"
    )
    checkpoint_dir = os.path.join("checkpoints", exp_name)
    os.makedirs(checkpoint_dir, exist_ok=True)

    metrics_dir = args.metrics_dir or checkpoint_dir
    os.makedirs(metrics_dir, exist_ok=True)
    metrics_path      = os.path.join(metrics_dir, f"{exp_name}_metrics.csv")
    best_metrics_path = os.path.join(metrics_dir, f"{exp_name}_best_metrics.json")

    # -------------------------------------------------
    # Comet
    # -------------------------------------------------
    experiment = Experiment(
        api_key=os.getenv("COMET_API_KEY"),
        project_name=os.getenv("COMET_PROJECT_NAME"),
        workspace=os.getenv("COMET_WORKSPACE"),
    )
    print("COMET:", experiment.url)
    experiment.set_name(args.run_id or exp_name)
    experiment.log_parameters({
        "lr":            args.lr,
        "batch":         args.batch,
        "dropout":       args.dropout,
        "num_res_units": args.num_res_units,
        "channels":      args.channels,
        "epochs":        args.epochs,
        "patience":      args.patience,
        "data":          args.data,
        "loss":          "ce",
    })

    # -------------------------------------------------
    # Data
    # -------------------------------------------------
    train_loader, val_loader = get_dataloaders(
        root_dir=args.root_dir,
        batch_size=args.batch,
        num_workers=8,
        dataset_type="basePart",
        min_annotations=1,
        target_class=None,   # multiclass: returns 3-channel label
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # -------------------------------------------------
    # Model
    # -------------------------------------------------
    model = UNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=4,          # 0=bg 1=prostate 2=rectum 3=urethra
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
    # Plain voxel-wise cross-entropy over all 4 classes (incl. background), no
    # Dice term. Takes logits (B, 4, ...) and class indices (B, ...).
    ce_loss = torch.nn.CrossEntropyLoss()

    def criterion(outputs, labels_single):
        return ce_loss(outputs, labels_single[:, 0])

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
                images        = batch["image"].to(device, non_blocking=True)
                labels        = batch["label"].to(device, non_blocking=True)
                labels_single = convert_labels(labels)

                optimizer.zero_grad(set_to_none=True)
                outputs = forward_padded(model, images, pad_multiple)
                loss    = criterion(outputs, labels_single)
                loss.backward()
                optimizer.step()

                train_loss  += loss.item() * images.size(0)
                experiment.log_metric("train_batch_loss", loss.item(), step=global_step)
                global_step += 1
                pbar.set_postfix({"loss": f"{loss.item():.4f}"})

            train_loss /= len(train_loader.dataset)

            # ---- VAL ----
            model.eval()
            val_loss   = 0.0
            stats      = empty_stats()
            with torch.no_grad():
                for batch in tqdm(val_loader, desc=f"Epoch {epoch+1}/{args.epochs} [Val]"):
                    images        = batch["image"].to(device, non_blocking=True)
                    labels        = batch["label"].to(device, non_blocking=True)
                    labels_single = convert_labels(labels)

                    outputs = forward_padded(model, images, pad_multiple)
                    loss    = criterion(outputs, labels_single)
                    val_loss += loss.item() * images.size(0)

                    preds = torch.argmax(outputs, dim=1, keepdim=True)
                    update_dice_stats(stats, preds, labels_single)

            val_loss /= len(val_loader.dataset)
            scheduler.step(val_loss)

            dice = dice_from_stats(stats)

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
                    "train_loss":           train_loss,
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
