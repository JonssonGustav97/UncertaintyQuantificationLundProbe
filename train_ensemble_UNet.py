import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import argparse
import csv
import json
import torch
import torch.optim as optim
from tqdm import tqdm
from monai.networks.nets import UNet
from comet_ml import Experiment

import dataloaderV2
import dataloader_crop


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
    parser.add_argument("--annotator",     type=str,   required=True,
                        help="Annotator name, e.g. 'radres_2'. Only that annotator's masks are used.")
    parser.add_argument("--lr",            type=float, default=1e-5,
                        help="Fine-tuning LR. Kept low since training starts from --pretrained_path.")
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
    parser.add_argument("--pretrained_path", type=str, default=os.path.join(
                            os.path.dirname(os.path.abspath(__file__)), "checkpoints",
                            "unet_lr0.0001_batch8_dropout0.3_res2_ch16x32x64x128x256",
                            "best_model.pth"),
                        help="Checkpoint (trained on all annotators pooled) to warm-start "
                             "each ensemble member from. Set to '' to train from scratch. "
                             "Must match --data (a crop run needs a crop checkpoint).")
    parser.add_argument("--data",          type=str,   default="resize",
                        choices=["resize", "crop"],
                        help="resize: dataloaderV2, volumes resampled to 256x256x64. "
                             "crop: dataloader_crop, resampled to 1x1x2.5 mm and "
                             "centre-cropped to 256x256x64.")
    args = parser.parse_args()

    channels = tuple(int(c.strip()) for c in args.channels.split(","))
    strides  = (2,) * (len(channels) - 1)
    ch_str   = "x".join(str(c) for c in channels)

    exp_name = (
        f"ensemble_{args.annotator}"
        f"_unet{'_crop' if args.data == 'crop' else ''}_lr{args.lr}_batch{args.batch}"
        f"_dropout{args.dropout}_res{args.num_res_units}_ch{ch_str}_ce"
    )
    checkpoint_dir = os.path.join("checkpoints_ensemble", args.annotator, exp_name)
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
        "annotator":       args.annotator,
        "lr":              args.lr,
        "batch":           args.batch,
        "dropout":         args.dropout,
        "num_res_units":   args.num_res_units,
        "channels":        args.channels,
        "epochs":          args.epochs,
        "patience":        args.patience,
        "pretrained_path": args.pretrained_path,
        "data":            args.data,
    })

    # -------------------------------------------------
    # Data
    # -------------------------------------------------
    get_dataloaders = (dataloader_crop if args.data == "crop"
                       else dataloaderV2).get_dataloaders
    train_loader, val_loader = get_dataloaders(
        root_dir=args.root_dir,
        batch_size=args.batch,
        num_workers=8,
        dataset_type="basePart",
        min_annotations=1,
        target_class=None,
        annotator=args.annotator,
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

    if args.pretrained_path and os.path.exists(args.pretrained_path):
        ckpt = torch.load(args.pretrained_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"Loaded pretrained weights from {args.pretrained_path}")
    else:
        print(f"[Warning] pretrained_path not found ({args.pretrained_path}) "
              f"— training {args.annotator} from scratch")

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10, min_lr=1e-7
    )
    # Plain voxel-wise cross-entropy over all 4 classes (incl. background), no
    # Dice term — the same loss as the pooled U-Net in train_UNet.py.
    ce_loss = torch.nn.CrossEntropyLoss()

    def criterion(outputs, labels_single):
        return ce_loss(outputs, labels_single[:, 0])

    fieldnames = [
        "run_id", "experiment", "epoch", "annotator",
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
                outputs = model(images)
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

                    outputs = model(images)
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
                "annotator":     args.annotator,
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
                f"[{args.annotator}] Epoch {epoch+1} | Train {train_loss:.4f} | Val {val_loss:.4f} | "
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
