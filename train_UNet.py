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
from comet_ml import Experiment

import dataloaderV2
import dataloader_crop
from organ_labels import (ORGAN_CHOICES, ALL_ORGANS, class_names, num_classes,
                          loader_target, exp_tag, to_class_index, to_soft_target)
from train_common import (LR, WEIGHT_DECAY, EPOCHS, VAL_EVERY, VAL_PATIENCE, ARCHS,
                          build_seg_net, make_optimizer, is_val_epoch, validate_patients,
                          SELECT_ON)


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


def soft_dice_loss(probs, target, eps=1e-6):
    """1 - soft Dice of the softmax against the (soft) target, per foreground
    class (background left out), summed over the whole batch and averaged over
    the classes. Batch-level sums keep it stable when a crop holds little organ."""
    p, t = probs[:, 1:], target[:, 1:]
    dims = (0, *range(2, p.dim()))
    inter = (p * t).sum(dims)
    denom = p.sum(dims) + t.sum(dims)
    return 1 - ((2 * inter + eps) / (denom + eps)).mean()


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

    # Optimiser, schedule, validation and stopping as in DrDryg/lundprobe-uncertainty:
    # see train_common.py.
    parser = argparse.ArgumentParser()
    parser.add_argument("--lr",            type=float, default=LR)
    parser.add_argument("--weight_decay",  type=float, default=WEIGHT_DECAY)
    parser.add_argument("--batch",         type=int,   default=2)
    parser.add_argument("--epochs",        type=int,   default=EPOCHS,
                        help="Also the length of the cosine lr schedule.")
    parser.add_argument("--patience",      type=int,   default=VAL_PATIENCE,
                        help="Early stopping: validations (= epochs) without improvement of the val loss.")
    parser.add_argument("--val_every",     type=int,   default=VAL_EVERY)
    parser.add_argument("--dropout",       type=float, default=0.3)
    parser.add_argument("--norm",          type=str,   default="instance", choices=["instance", "batch"],
                        help="instance (as DrDryg) or batch (the earlier runs).")
    parser.add_argument("--arch",          type=str,   default="unet", choices=ARCHS,
                        help="unet: MONAI UNet (the earlier runs). basicunet: MONAI BasicUNet, "
                             "without UNet's checkerboard and capped output (train_common.build_seg_net).")
    parser.add_argument("--num_res_units", type=int,   default=2,
                        help="UNet only.")
    parser.add_argument("--channels",      type=str,   default="32,64,128,256,512",
                        help="Comma-separated UNet channel sizes, e.g. 32,64,128,256,512")
    parser.add_argument("--run_id",        type=str,   default=None)
    parser.add_argument("--metrics_dir",   type=str,   default=None)
    parser.add_argument("--root_dir",      type=str,
                        default=os.environ.get("LUNDPROBE_ROOT", r"F:\dataset\LundProbe\lund-probe"),
                        help="Folder with basePart/ and extendedPart/. Defaults to $LUNDPROBE_ROOT. "
                             "The cache folder follows $LUNDPROBE_CACHE (see dataloaderV2).")
    parser.add_argument("--data",          type=str,   default="crop",
                        choices=["crop"],
                        help="crop: dataloader_crop, 1x1x2.5 mm, centre 256x256x64 (the validation "
                             "against the rater mean needs it).")
    parser.add_argument("--organ",         type=str,   default="multiclass",
                        choices=ORGAN_CHOICES,
                        help="multiclass: one 4-class network (prostate without urethra). "
                             "prostate / urethra / rectum: one binary network for that organ "
                             "(the prostate whole). See organ_labels.py.")
    parser.add_argument("--num_workers",   type=int,   default=8)
    parser.add_argument("--no_amp",        action="store_true",
                        help="Disable bf16 autocast (on by default on CUDA).")
    parser.add_argument("--gpu_mem_fraction", type=float, default=0.9,
                        help="Cap on PyTorch's share of the GPU memory. Below the cap PyTorch "
                             "reuses its cache; without it the cache keeps growing and on "
                             "Windows the driver spills it into system RAM (sysmem fallback), "
                             "which slows training several times instead of raising out of memory.")
    parser.add_argument("--dice_weight",   type=float, default=0.0,
                        help="Loss = (1 - w) * CE + w * soft Dice loss. 0 (default): CE only.")
    args = parser.parse_args()
    if not 0.0 <= args.dice_weight <= 1.0:
        parser.error("--dice_weight must be in [0, 1]")

    channels = tuple(int(c.strip()) for c in args.channels.split(","))
    strides  = (2,) * (len(channels) - 1)
    ch_str   = "x".join(str(c) for c in channels)
    # Every spatial dim must survive len(strides) halvings.
    pad_multiple = 2 ** len(strides)

    if not os.path.isdir(os.path.join(args.root_dir, "basePart")):
        raise FileNotFoundError(
            f"No basePart/ folder under {args.root_dir}. Pass --root_dir or set LUNDPROBE_ROOT.")
    print("Data:", args.root_dir)

    exp_name = (
        f"unet_crop{exp_tag(args.organ)}"
        f"_lr{args.lr}_batch{args.batch}"
        f"_dropout{args.dropout}"
        f"{'_basic' if args.arch == 'basicunet' else f'_res{args.num_res_units}'}_ch{ch_str}"
        f"_ce{'_in' if args.norm == 'instance' else ''}"
        # CE-only runs keep their old names.
        f"{f'_dice{args.dice_weight}' if args.dice_weight > 0 else ''}"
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
        "weight_decay":  args.weight_decay,
        "optimizer":     "AdamW + cosine annealing",
        "batch":         args.batch,
        "dropout":       args.dropout,
        "norm":          args.norm,
        "arch":          args.arch,
        "num_res_units": args.num_res_units,
        "channels":      args.channels,
        "epochs":        args.epochs,
        "patience":      f"{args.patience} validations",
        "val_every":     args.val_every,
        "selection":     "val loss ((1 - w) BCE + w Dice loss) vs rater mean (whole volumes), every epoch",
        "data":          args.data,
        "organ":         args.organ,
        "loss":          ("ce (soft target)" if args.dice_weight == 0 else
                          f"{1 - args.dice_weight:g} * ce + {args.dice_weight:g} * soft dice (soft target)"),
        "dice_weight":   args.dice_weight,
        "image":         "T2 / median body intensity",
    })

    # -------------------------------------------------
    # Data: training samples per (patient, annotator); validation per patient
    # against the mean of its annotators
    # -------------------------------------------------
    train_loader, _ = dataloader_crop.get_dataloaders(
        root_dir=args.root_dir,
        batch_size=args.batch,
        num_workers=args.num_workers,
        dataset_type="basePart",
        min_annotations=1,
        target_class=loader_target(args.organ),   # None: all three masks
    )
    val_loader = dataloader_crop.get_val_patient_loader(args.root_dir, num_workers=args.num_workers)
    print(f"Validation: {len(val_loader.dataset)} patients, every {args.val_every} epochs")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.gpu_mem_fraction)
    use_amp = device.type == "cuda" and not args.no_amp
    # bf16 needs Ampere (A100, RTX 30xx) or newer; older GPUs fail in cuBLAS.
    if use_amp and not torch.cuda.is_bf16_supported():
        print("bf16 not supported on this GPU - training in float32 instead.")
        use_amp = False
    print("AMP:", "bf16" if use_amp else "off (float32)")
    experiment.log_parameter("amp", "bf16" if use_amp else "off")

    # -------------------------------------------------
    # Model
    # -------------------------------------------------
    model = build_seg_net(
        args.arch,
        in_channels=1,
        out_channels=num_classes(args.organ),   # 4 (multiclass) or 2 (bg, organ)
        channels=channels,
        dropout=args.dropout,
        norm=args.norm,
        num_res_units=args.num_res_units,
    ).to(device)

    optimizer, scheduler = make_optimizer(model, args.lr, args.weight_decay, args.epochs)
    # Voxel-wise cross-entropy, plus a soft Dice term when --dice_weight > 0:
    # (1 - w) * CE + w * Dice loss.
    ce_loss = torch.nn.CrossEntropyLoss()
    w_dice  = args.dice_weight

    # Soft targets: with dataloader_crop the label is the fraction of each
    # voxel inside the annotator's contour (organ_labels.to_soft_target).
    def criterion(outputs, labels):
        target = to_soft_target(labels, args.organ)
        loss = (1 - w_dice) * ce_loss(outputs, target)
        if w_dice > 0:
            loss = loss + w_dice * soft_dice_loss(torch.softmax(outputs, dim=1), target)
        return loss

    # The network runs in bf16 under autocast; softmax and losses in float32.
    def forward(images):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            return forward_padded(model, images, pad_multiple).float()

    def predict_softmax(images):
        return torch.softmax(forward(images), dim=1)

    fieldnames = [
        "run_id", "experiment", "epoch",
        "lr", "batch", "dropout", "num_res_units", "channels",
        "train_loss", "val_loss", "val_bce", "val_mse",
        "dice_prostate", "dice_rectum", "dice_urethra",
        "is_best",
    ]

    def save(path, epoch, **extra):
        torch.save({
            "epoch":            epoch,
            "model_state_dict": model.state_dict(),
            "organ":            args.organ,
            "out_channels":     num_classes(args.organ),
            "channels":         args.channels,
            "arch":             args.arch,
            "num_res_units":    args.num_res_units,
            "dropout":          args.dropout,
            "norm":             args.norm,
            "dice_weight":      args.dice_weight,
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
                outputs = forward(images)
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
                print(f"Epoch {epoch} | Train {train_loss:.5f} | lr {lr_now:.2e}")
                continue

            # ---- VAL: whole volumes vs the rater mean ----
            model.eval()
            val = validate_patients(predict_softmax, tqdm(val_loader, desc=f"Epoch {epoch} [Val]"),
                                    args.organ, device)
            dice = {o: val.get(f"dice_{o}", float("nan")) for o in ALL_ORGANS}
            # Validation loss = the training loss against the rater mean:
            # (1 - w) * BCE + w * Dice loss (w = 0: the BCE alone, as before).
            val_loss = (1 - w_dice) * val[SELECT_ON] + w_dice * val["dice_loss"]

            experiment.log_metrics({
                "train_loss":    train_loss,
                "val_bce":       val["bce"],
                "val_mse":       val["mse"],
                "val_dice_loss": val["dice_loss"],
                "val_loss":      val_loss,
                **{f"dice_{o}": d for o, d in dice.items() if d == d},
                "learning_rate": lr_now,
            }, step=epoch)

            row = {
                "run_id":        args.run_id or exp_name,
                "experiment":    exp_name,
                "epoch":         epoch,
                "lr":            args.lr,
                "batch":         args.batch,
                "dropout":       args.dropout,
                "num_res_units": args.num_res_units,
                "channels":      args.channels,
                "train_loss":    train_loss,
                "val_loss":      val_loss,
                "val_bce":       val["bce"],
                "val_mse":       val["mse"],
                "dice_prostate": dice["prostate"],
                "dice_rectum":   dice["rectum"],
                "dice_urethra":  dice["urethra"],
                "is_best":       False,
            }

            print(
                f"Epoch {epoch} | Train {train_loss:.5f} | val loss {val_loss:.6f} | BCE {val['bce']:.6f} | "
                f"Dice loss {val['dice_loss']:.4f} | MSE {val['mse']:.6f} | "
                f"P={dice['prostate']:.4f}  U={dice['urethra']:.4f} | lr {lr_now:.2e}"
            )

            save(os.path.join(checkpoint_dir, "last_model.pth"), epoch, val_bce=val["bce"], val_mse=val["mse"])
            if val_loss < best_val:
                best_val       = val_loss
                no_improve     = 0
                row["is_best"] = True
                save(os.path.join(checkpoint_dir, "best_model.pth"), epoch,
                     train_loss=train_loss, val_loss=val_loss, val_bce=val["bce"], val_mse=val["mse"],
                     val_dice_loss=val["dice_loss"], dice_prostate=dice["prostate"], dice_rectum=dice["rectum"],
                     dice_urethra=dice["urethra"])
                with open(best_metrics_path, "w") as f:
                    json.dump({**row, "dice_weight": args.dice_weight, "val_dice_loss": val["dice_loss"]}, f, indent=2)
                print(f"  New best model saved (val loss {best_val:.6f}).")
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
