"""
The input is the image plus one constant channel per annotator (RATERS order):
1 for the annotator whose mask is the target, 0 for the others, so
in_channels = 1 + 9. The network learns p(voxel | image, annotator), i.e. each
annotator's style, from all training contours with shared features, instead
of nine separate models on nine different patient subsets (train_ensemble_UNet.py).

Inference (predict_all_raters below): predict every annotator by switching
its channel on and treat the nine maps as the nine samples; their mean is the
predicted agreement, their spread the predicted observer variability.

"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset
from tqdm import tqdm
from monai.data import DataLoader
from comet_ml import Experiment

import dataloaderV2
import dataloader_crop
from organ_labels import (ORGAN_CHOICES, ALL_ORGANS, class_names, num_classes,
                          loader_target, exp_tag, to_class_index, to_soft_target)
from train_UNet import forward_padded, append_metrics_row, soft_dice_loss
from train_common import (LR, WEIGHT_DECAY, EPOCHS, VAL_EVERY, VAL_PATIENCE, ARCHS,
                          build_seg_net, make_optimizer, is_val_epoch, validate_patients,
                          SELECT_ON)

# One input channel per annotator, in this order (fixed: checkpoints depend on it).
RATERS = ["medstudent_1", "medstudent_2", "medstudent_3",
          "rad_1", "rad_2", "radres_1", "radres_2", "urores_1", "urores_2"]


def rater_index(mask_path):
    """mask_prostate_<rater>.nii(.gz) -> index into RATERS."""
    name = os.path.basename(mask_path).lower()
    for prefix in ("mask_prostate_", "mask_urethra_"):
        name = name.replace(prefix, "")
    name = name.replace(".nii.gz", "").replace(".nii", "")
    if name not in RATERS:
        raise ValueError(f"Unknown annotator '{name}' in {mask_path}")
    return RATERS.index(name)


class WithRater(Dataset):
    """Adds the sample's annotator index ("rater") to the loader's items.

    Wraps dataloader*'s AugmentedDataset; the annotator is read from the mask
    path of the underlying data dict, so the PersistentDataset cache (keyed on
    those dicts) is reused unchanged."""

    def __init__(self, aug_ds):
        self.aug_ds = aug_ds
        self.raters = [rater_index(d["prostate"]) for d in aug_ds.ds.data]

    def __len__(self):
        return len(self.aug_ds)

    def __getitem__(self, idx):
        item = self.aug_ds[idx]
        item["rater"] = torch.tensor(self.raters[idx], dtype=torch.long)
        return item


def condition(images, raters):
    """(B, 1, ...) image + (B,) annotator indices -> (B, 1 + 9, ...)."""
    onehot = F.one_hot(raters, len(RATERS)).to(images.dtype)
    onehot = onehot.view(*onehot.shape, *([1] * (images.dim() - 2)))
    return torch.cat([images, onehot.expand(-1, -1, *images.shape[2:])], dim=1)


@torch.no_grad()
def predict_all_raters(model, images, pad_multiple=16, raters=None):
    """Softmax maps for every annotator: (B, C, ...) -> (R, B, C, ...),
    R = len(raters) (default all nine)."""
    raters = range(len(RATERS)) if raters is None else raters
    out = []
    for r in raters:
        idx = torch.full((images.shape[0],), r, dtype=torch.long, device=images.device)
        out.append(torch.softmax(forward_padded(model, condition(images, idx), pad_multiple), dim=1))
    return torch.stack(out)


# -------------------------------------------------
# Dice helpers
# -------------------------------------------------

def empty_stats(class_ids):
    return {cid: {"intersection": 0.0, "denominator": 0.0} for cid in class_ids}


def update_dice_stats(stats, pred, target):
    for cid in stats:
        pm = (pred == cid)
        tm = (target == cid)
        stats[cid]["intersection"] += (pm & tm).sum().item()
        stats[cid]["denominator"]  += pm.sum().item() + tm.sum().item()


def dice_from_stats(stats, class_ids, eps=1e-6):
    return {name: (2.0 * stats[cid]["intersection"] + eps) / (stats[cid]["denominator"] + eps)
            for cid, name in class_ids.items()}


# -------------------------------------------------
# Main
# -------------------------------------------------

if __name__ == "__main__":

    # Optimiser, schedule, validation and stopping as in DrDryg/lundprobe-uncertainty
    # (train_common.py). Validation as his `per_rater` inference: the mean of the
    # nine annotator-conditioned predictions against the rater mean.
    parser = argparse.ArgumentParser()
    parser.add_argument("--lr",            type=float, default=LR)
    parser.add_argument("--weight_decay",  type=float, default=WEIGHT_DECAY)
    parser.add_argument("--batch",         type=int,   default=2)
    parser.add_argument("--epochs",        type=int,   default=EPOCHS,
                        help="Also the length of the cosine lr schedule.")
    parser.add_argument("--patience",      type=int,   default=VAL_PATIENCE,
                        help="Early stopping: validations (= epochs) without improvement of the val loss.")
    parser.add_argument("--val_every",     type=int,   default=VAL_EVERY)
    parser.add_argument("--dropout",       type=float, default=0.0)
    parser.add_argument("--norm",          type=str,   default="instance", choices=["instance", "batch"])
    parser.add_argument("--arch",          type=str,   default="unet", choices=ARCHS,
                        help="unet: MONAI UNet (the earlier runs). basicunet: MONAI BasicUNet, "
                             "as train_UNet.py (train_common.build_seg_net).")
    parser.add_argument("--num_res_units", type=int,   default=2,
                        help="UNet only.")
    parser.add_argument("--channels",      type=str,   default="32,64,128,256,512",
                        help="Comma-separated UNet channel sizes, e.g. 32,64,128,256,512")
    parser.add_argument("--run_id",        type=str,   default=None)
    parser.add_argument("--metrics_dir",   type=str,   default=None)
    parser.add_argument("--root_dir",      type=str,
                        default=os.environ.get("LUNDPROBE_ROOT", r"F:\dataset\LundProbe\lund-probe"),
                        help="Folder with basePart/. Defaults to $LUNDPROBE_ROOT.")
    parser.add_argument("--data",          type=str,   default="crop", choices=["crop"])
    parser.add_argument("--organ",         type=str,   default="multiclass",
                        choices=ORGAN_CHOICES,
                        help="multiclass, or one binary network per organ (organ_labels.py).")
    parser.add_argument("--num_workers",   type=int,   default=8)
    parser.add_argument("--dice_weight",   type=float, default=0.0,
                        help="Loss = (1 - w) * CE + w * soft Dice loss, and the val loss the same "
                             "against the rater mean. 0 (default): CE only.")
    parser.add_argument("--no_amp",        action="store_true",
                        help="Disable bf16 autocast (on by default on CUDA).")
    parser.add_argument("--gpu_mem_fraction", type=float, default=0.9,
                        help="Cap on PyTorch's share of the GPU memory (see train_UNet.py).")
    args = parser.parse_args()
    if not 0.0 <= args.dice_weight <= 1.0:
        parser.error("--dice_weight must be in [0, 1]")

    # Comet settings from the gitignored comet_settings.py, as the multirun
    # launchers do; variables already set in the shell win.
    try:
        from comet_settings import COMET_ENV
        for key, value in COMET_ENV.items():
            os.environ.setdefault(key, value)
    except ImportError:
        print("No comet_settings.py; using COMET_* from the environment.")

    channels = tuple(int(c.strip()) for c in args.channels.split(","))
    strides  = (2,) * (len(channels) - 1)
    ch_str   = "x".join(str(c) for c in channels)
    pad_multiple = 2 ** len(strides)

    if not os.path.isdir(os.path.join(args.root_dir, "basePart")):
        raise FileNotFoundError(
            f"No basePart/ folder under {args.root_dir}. Pass --root_dir or set LUNDPROBE_ROOT.")
    print("Data:", args.root_dir)

    exp_name = (
        f"condunet_crop{exp_tag(args.organ)}"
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
        "selection":     "val loss ((1 - w) BCE + w Dice loss) of the mean over the 9 annotators vs rater mean, every epoch",
        "data":          args.data,
        "organ":         args.organ,
        "loss":          ("ce (soft target)" if args.dice_weight == 0 else
                          f"{1 - args.dice_weight:g} * ce + {args.dice_weight:g} * soft dice (soft target)"),
        "dice_weight":   args.dice_weight,
        "conditioning":  "rater one-hot",
        "image":         "T2 / median body intensity",
    })

    # -------------------------------------------------
    # Data: the usual training loader plus the annotator of every sample;
    # validation per patient against the mean of its annotators
    # -------------------------------------------------
    train_loader, _ = dataloader_crop.get_dataloaders(
        root_dir=args.root_dir,
        batch_size=args.batch,
        num_workers=args.num_workers,
        dataset_type="basePart",
        min_annotations=1,
        target_class=loader_target(args.organ),
    )
    train_ds = WithRater(train_loader.dataset)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=args.num_workers, pin_memory=False)
    counts = torch.bincount(torch.tensor(train_ds.raters), minlength=len(RATERS)).tolist()
    print("Train masks per annotator:", dict(zip(RATERS, counts)))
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
        in_channels=1 + len(RATERS),
        out_channels=num_classes(args.organ),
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
    def predict_softmax(images):
        # mean over the nine annotator-conditioned predictions
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            return predict_all_raters(model, images, pad_multiple).float().mean(dim=0)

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
            "in_channels":      1 + len(RATERS),
            "out_channels":     num_classes(args.organ),
            "channels":         args.channels,
            "arch":             args.arch,
            "num_res_units":    args.num_res_units,
            "dropout":          args.dropout,
            "norm":             args.norm,
            "raters":           RATERS,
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
                raters = batch["rater"].to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    outputs = forward_padded(model, condition(images, raters), pad_multiple)
                loss    = criterion(outputs.float(), labels)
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

            # ---- VAL: mean of the nine annotators vs the rater mean ----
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
