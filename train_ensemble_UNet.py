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
from organ_labels import (ORGAN_CHOICES, ALL_ORGANS, class_names, num_classes,
                          loader_target, exp_tag, to_class_index, to_soft_target)
from train_common import (LR, WEIGHT_DECAY, EPOCHS, VAL_EVERY, VAL_PATIENCE,
                          make_optimizer, is_val_epoch, validate_patients, SELECT_ON)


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

    # Optimiser, schedule, validation and stopping as in train_UNet.py /
    # DrDryg (train_common.py), except: the lr is the low fine-tuning lr, since
    # each member starts from the pooled U-Net, and a member is validated against
    # its OWN annotator's masks (the annotator it models), not the rater mean.
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotator",     type=str,   required=True,
                        help="Annotator name, e.g. 'radres_2'. Only that annotator's masks are used.")
    parser.add_argument("--lr",            type=float, default=1e-5,
                        help="Fine-tuning LR. Kept low since training starts from --pretrained_path.")
    parser.add_argument("--weight_decay",  type=float, default=WEIGHT_DECAY)
    parser.add_argument("--batch",         type=int,   default=2)
    parser.add_argument("--epochs",        type=int,   default=EPOCHS,
                        help="Also the length of the cosine lr schedule.")
    parser.add_argument("--patience",      type=int,   default=VAL_PATIENCE,
                        help="Early stopping: validations (= epochs) without improvement of the val BCE.")
    parser.add_argument("--val_every",     type=int,   default=VAL_EVERY)
    parser.add_argument("--dropout",       type=float, default=0.3)
    parser.add_argument("--norm",          type=str,   default="instance", choices=["instance", "batch"],
                        help="Overridden by the pretrained checkpoint's norm when it records one.")
    parser.add_argument("--num_res_units", type=int,   default=2)
    parser.add_argument("--channels",      type=str,   default="32,64,128,256,512",
                        help="Comma-separated UNet channel sizes; must match the pretrained U-Net.")
    parser.add_argument("--run_id",        type=str,   default=None)
    parser.add_argument("--metrics_dir",   type=str,   default=None)
    parser.add_argument("--root_dir",      type=str,
                        default=os.environ.get("LUNDPROBE_ROOT", r"F:\dataset\LundProbe\lund-probe"),
                        help="Folder with basePart/. Defaults to $LUNDPROBE_ROOT.")
    parser.add_argument("--pretrained_path", type=str, default="",
                        help="Checkpoint of the pooled U-Net (train_UNet.py, same --organ and "
                             "channels) to warm-start each ensemble member from. '' = from scratch.")
    parser.add_argument("--data",          type=str,   default="crop", choices=["crop"])
    parser.add_argument("--organ",         type=str,   default="multiclass",
                        choices=ORGAN_CHOICES,
                        help="multiclass: 4-class network. prostate / urethra / rectum: binary "
                             "network for that organ; --pretrained_path must then be a U-Net "
                             "trained with the same --organ. See organ_labels.py.")
    parser.add_argument("--num_workers",   type=int,   default=8)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pretrained = None
    if args.pretrained_path and os.path.exists(args.pretrained_path):
        pretrained = torch.load(args.pretrained_path, map_location=device, weights_only=False)
        args.norm = pretrained.get("norm", "batch")      # older U-Nets did not record it: batch norm
    elif args.pretrained_path:
        raise FileNotFoundError(f"--pretrained_path not found: {args.pretrained_path}")

    channels = tuple(int(c.strip()) for c in args.channels.split(","))
    strides  = (2,) * (len(channels) - 1)
    ch_str   = "x".join(str(c) for c in channels)

    exp_name = (
        f"ensemble_{args.annotator}"
        f"_unet_crop{exp_tag(args.organ)}"
        f"_lr{args.lr}_batch{args.batch}"
        f"_dropout{args.dropout}_res{args.num_res_units}_ch{ch_str}_ce"
        f"{'_in' if args.norm == 'instance' else ''}"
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
        "weight_decay":    args.weight_decay,
        "optimizer":       "AdamW + cosine annealing",
        "batch":           args.batch,
        "dropout":         args.dropout,
        "norm":            args.norm,
        "num_res_units":   args.num_res_units,
        "channels":        args.channels,
        "epochs":          args.epochs,
        "patience":        f"{args.patience} validations",
        "val_every":       args.val_every,
        "selection":       "val BCE vs this annotator's masks (whole volumes), every epoch",
        "pretrained_path": args.pretrained_path,
        "data":            args.data,
        "organ":           args.organ,
        "image":           "T2 / median body intensity",
    })

    # -------------------------------------------------
    # Data: this annotator only, for training and validation
    # -------------------------------------------------
    train_loader, _ = dataloader_crop.get_dataloaders(
        root_dir=args.root_dir,
        batch_size=args.batch,
        num_workers=args.num_workers,
        dataset_type="basePart",
        min_annotations=1,
        target_class=loader_target(args.organ),
        annotator=args.annotator,
    )
    val_loader = dataloader_crop.get_val_patient_loader(
        args.root_dir, num_workers=args.num_workers, annotator=args.annotator)
    print(f"Validation: {len(val_loader.dataset)} patients of {args.annotator}, "
          f"every {args.val_every} epochs")

    # -------------------------------------------------
    # Model
    # -------------------------------------------------
    model = UNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=num_classes(args.organ),   # 4 (multiclass) or 2 (bg, organ)
        channels=channels,
        strides=strides,
        num_res_units=args.num_res_units,
        dropout=args.dropout,
        act="relu",
        norm=args.norm,
    ).to(device)

    if pretrained is not None:
        model.load_state_dict(pretrained["model_state_dict"])
        print(f"Loaded pretrained weights from {args.pretrained_path} (norm {args.norm})")
    else:
        print(f"[Warning] no --pretrained_path — training {args.annotator} from scratch")

    optimizer, scheduler = make_optimizer(model, args.lr, args.weight_decay, args.epochs)
    # Plain voxel-wise cross-entropy, no Dice term — as the pooled U-Net.
    ce_loss = torch.nn.CrossEntropyLoss()

    # Soft targets: with dataloader_crop the label is the fraction of each
    # voxel inside the annotator's contour (organ_labels.to_soft_target).
    def criterion(outputs, labels):
        return ce_loss(outputs, to_soft_target(labels, args.organ))

    def predict_softmax(images):
        return torch.softmax(model(images), dim=1)

    fieldnames = [
        "run_id", "experiment", "epoch", "annotator",
        "lr", "batch", "dropout", "num_res_units", "channels",
        "train_loss", "val_loss", "val_bce", "val_mse",
        "dice_prostate", "dice_rectum", "dice_urethra",
        "is_best",
    ]

    def save(path, epoch, **extra):
        torch.save({
            "epoch":            epoch,
            "model_state_dict": model.state_dict(),
            "annotator":        args.annotator,
            "organ":            args.organ,
            "out_channels":     num_classes(args.organ),
            "channels":         args.channels,
            "num_res_units":    args.num_res_units,
            "dropout":          args.dropout,
            "norm":             args.norm,
            **extra,
        }, path)

    best_val    = float("inf")
    no_improve  = 0
    global_step = 0

    # -------------------------------------------------
    # Training loop (epochs counted from 1)
    # -------------------------------------------------
    try:
        for epoch in range(1, args.epochs + 1):

            # ---- TRAIN ----
            model.train()
            train_loss = 0.0
            pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [Train]")
            for batch in pbar:
                images = batch["image"].to(device, non_blocking=True)
                labels = batch["label"].to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                outputs = model(images)
                loss    = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                train_loss  += loss.item() * images.size(0)
                experiment.log_metric("train_batch_loss", loss.item(), step=global_step)
                global_step += 1
                pbar.set_postfix({"loss": f"{loss.item():.4f}"})

            train_loss /= len(train_loader.dataset)
            lr_now = optimizer.param_groups[0]["lr"]
            scheduler.step()

            if not is_val_epoch(epoch, args.epochs, args.val_every):
                experiment.log_metrics({"train_loss": train_loss, "learning_rate": lr_now}, step=epoch)
                print(f"[{args.annotator}] Epoch {epoch} | Train {train_loss:.5f} | lr {lr_now:.2e}")
                continue

            # ---- VAL: whole volumes vs this annotator's masks ----
            model.eval()
            val = validate_patients(predict_softmax, tqdm(val_loader, desc=f"Epoch {epoch} [Val]"),
                                    args.organ, device)
            dice = {o: val.get(f"dice_{o}", float("nan")) for o in ALL_ORGANS}

            experiment.log_metrics({
                "train_loss":    train_loss,
                "val_bce":       val["bce"],
                "val_mse":       val["mse"],
                **{f"dice_{o}": d for o, d in dice.items() if d == d},
                "learning_rate": lr_now,
            }, step=epoch)

            row = {
                "run_id":        args.run_id or exp_name,
                "experiment":    exp_name,
                "epoch":         epoch,
                "annotator":     args.annotator,
                "lr":            args.lr,
                "batch":         args.batch,
                "dropout":       args.dropout,
                "num_res_units": args.num_res_units,
                "channels":      args.channels,
                "train_loss":    train_loss,
                "val_loss":      val[SELECT_ON],
                "val_bce":       val["bce"],
                "val_mse":       val["mse"],
                "dice_prostate": dice["prostate"],
                "dice_rectum":   dice["rectum"],
                "dice_urethra":  dice["urethra"],
                "is_best":       False,
            }

            print(
                f"[{args.annotator}] Epoch {epoch} | Train {train_loss:.5f} | val BCE {val['bce']:.6f} | MSE {val['mse']:.6f} | "
                f"P={dice['prostate']:.4f}  U={dice['urethra']:.4f} | lr {lr_now:.2e}"
            )

            save(os.path.join(checkpoint_dir, "last_model.pth"), epoch, val_bce=val["bce"], val_mse=val["mse"])
            if val[SELECT_ON] < best_val:
                best_val       = val[SELECT_ON]
                no_improve     = 0
                row["is_best"] = True
                save(os.path.join(checkpoint_dir, "best_model.pth"), epoch,
                     train_loss=train_loss, val_loss=val[SELECT_ON], val_bce=val["bce"], val_mse=val["mse"],
                     dice_prostate=dice["prostate"], dice_rectum=dice["rectum"],
                     dice_urethra=dice["urethra"])
                with open(best_metrics_path, "w") as f:
                    json.dump(row, f, indent=2)
                print(f"  New best model saved (val {SELECT_ON.upper()} {best_val:.6f}).")
            else:
                no_improve += 1
                print(f"  No improvement {no_improve}/{args.patience} validations")

            append_metrics_row(metrics_path, row, fieldnames)
            save(os.path.join(checkpoint_dir, f"epoch_{epoch}.pth"), epoch, val_bce=val["bce"], val_mse=val["mse"])

            if no_improve >= args.patience:
                print("Early stopping.")
                break

    finally:
        experiment.end()
