"""
Conditional Ensemble: a U-Net conditioned on the annotator. The input is the
image plus one constant channel per annotator (RATERS order): 1 for the
annotator whose mask is the target, 0 for the others, so in_channels = 1 + 9.
The network learns p(voxel | image, annotator), i.e. each annotator's style,
from all training contours with shared features.

Inference (predict_all_raters): predict every annotator by switching its channel
on and treat the nine maps as the nine samples; their mean is the predicted
agreement, their spread the predicted observer variability.

Run from the repository root (multirun_condunet.py runs the configurations used):
    python -m training.train_conditioned_ensemble --organ prostate --arch basicunet
"""
import argparse
import json
import os

import torch
import torch.nn.functional as F
from comet_ml import Experiment
from monai.data import DataLoader
from torch.utils.data import Dataset
from tqdm import tqdm

from uq import dataloader_crop
from uq.organ_labels import NUM_CLASSES, ORGAN_CHOICES, exp_tag, to_soft_target
from training.train_UNet import append_metrics_row, forward_padded, soft_dice_loss
from uq.train_common import (ARCHS, EPOCHS, LR, SELECT_ON, VAL_EVERY, VAL_PATIENCE, WEIGHT_DECAY,
                          build_seg_net, is_val_epoch, make_optimizer, validate_patients)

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

    Wraps dataloader_crop's AugmentedDataset; the annotator is read from the mask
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


if __name__ == "__main__":
    # Optimiser, schedule, validation and stopping as in train_common.py. The
    # validation prediction is the mean of the nine annotator-conditioned predictions.
    parser = argparse.ArgumentParser()
    parser.add_argument("--organ",         type=str,   required=True, choices=ORGAN_CHOICES)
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
                        help="unet: MONAI UNet. basicunet: MONAI BasicUNet (train_common.build_seg_net).")
    parser.add_argument("--num_res_units", type=int,   default=2,
                        help="UNet only.")
    parser.add_argument("--channels",      type=str,   default="32,64,128,256,512",
                        help="Comma-separated channel sizes per level.")
    parser.add_argument("--run_id",        type=str,   default=None)
    parser.add_argument("--metrics_dir",   type=str,   default=None)
    parser.add_argument("--root_dir",      type=str,
                        default=os.environ.get("LUNDPROBE_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "lund-probe")),
                        help="Folder with basePart/. Defaults to $LUNDPROBE_ROOT.")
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

    # Comet settings from the gitignored comet_settings.py; variables already set
    # in the shell win.
    try:
        from comet_settings import COMET_ENV
        for key, value in COMET_ENV.items():
            os.environ.setdefault(key, value)
    except ImportError:
        print("No comet_settings.py; using COMET_* from the environment.")

    channels = tuple(int(c.strip()) for c in args.channels.split(","))
    ch_str   = "x".join(str(c) for c in channels)
    pad_multiple = 2 ** (len(channels) - 1)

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
        f"{f'_dice{args.dice_weight}' if args.dice_weight > 0 else ''}"
    )
    checkpoint_dir = os.path.join("checkpoints", exp_name)
    os.makedirs(checkpoint_dir, exist_ok=True)

    metrics_dir = args.metrics_dir or checkpoint_dir
    os.makedirs(metrics_dir, exist_ok=True)
    metrics_path      = os.path.join(metrics_dir, f"{exp_name}_metrics.csv")
    best_metrics_path = os.path.join(metrics_dir, f"{exp_name}_best_metrics.json")

    experiment = Experiment(
        api_key=os.getenv("COMET_API_KEY"),
        project_name=os.getenv("COMET_PROJECT_NAME"),
        workspace=os.getenv("COMET_WORKSPACE"),
        disabled=not os.getenv("COMET_API_KEY"),   # no key: train without logging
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
        "organ":         args.organ,
        "loss":          ("ce (soft target)" if args.dice_weight == 0 else
                          f"{1 - args.dice_weight:g} * ce + {args.dice_weight:g} * soft dice (soft target)"),
        "dice_weight":   args.dice_weight,
        "conditioning":  "rater one-hot",
        "image":         "T2 / median body intensity",
    })

    # The usual training loader plus the annotator of every sample; validation
    # per patient against the mean of its annotators.
    train_loader, _ = dataloader_crop.get_dataloaders(
        root_dir=args.root_dir,
        batch_size=args.batch,
        num_workers=args.num_workers,
        dataset_type="basePart",
        min_annotations=1,
        target_class=args.organ,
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

    model = build_seg_net(
        args.arch,
        in_channels=1 + len(RATERS),
        out_channels=NUM_CLASSES,
        channels=channels,
        dropout=args.dropout,
        norm=args.norm,
        num_res_units=args.num_res_units,
    ).to(device)

    optimizer, scheduler = make_optimizer(model, args.lr, args.weight_decay, args.epochs)
    ce_loss = torch.nn.CrossEntropyLoss()
    w_dice  = args.dice_weight

    def criterion(outputs, labels):
        """(1 - w) * CE + w * Dice loss against the soft target."""
        target = to_soft_target(labels)
        loss = (1 - w_dice) * ce_loss(outputs, target)
        if w_dice > 0:
            loss = loss + w_dice * soft_dice_loss(torch.softmax(outputs, dim=1), target)
        return loss

    # The network runs in bf16 under autocast; softmax and losses in float32.
    def predict_softmax(images):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            return predict_all_raters(model, images, pad_multiple).float().mean(dim=0)

    fieldnames = [
        "run_id", "experiment", "epoch",
        "lr", "batch", "dropout", "num_res_units", "channels",
        "train_loss", "val_loss", "val_bce", "val_mse", "dice",
        "is_best",
    ]

    def save(path, epoch, **extra):
        torch.save({
            "epoch":            epoch,
            "model_state_dict": model.state_dict(),
            "organ":            args.organ,
            "in_channels":      1 + len(RATERS),
            "out_channels":     NUM_CLASSES,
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

    # Epochs counted from 1.
    try:
        for epoch in range(1, args.epochs + 1):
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

            # The mean of the nine annotators against the rater mean; the val loss
            # is the training loss against it: (1 - w) * BCE + w * Dice loss.
            model.eval()
            val = validate_patients(predict_softmax, tqdm(val_loader, desc=f"Epoch {epoch} [Val]"),
                                    args.organ, device)
            val_loss = (1 - w_dice) * val[SELECT_ON] + w_dice * val["dice_loss"]

            experiment.log_metrics({
                "train_loss":    train_loss,
                "val_bce":       val["bce"],
                "val_mse":       val["mse"],
                "val_dice_loss": val["dice_loss"],
                "val_loss":      val_loss,
                "dice":          val["dice"],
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
                "dice":          val["dice"],
                "is_best":       False,
            }

            print(
                f"Epoch {epoch} | Train {train_loss:.5f} | val loss {val_loss:.6f} | BCE {val['bce']:.6f} | "
                f"Dice loss {val['dice_loss']:.4f} | MSE {val['mse']:.6f} | Dice {val['dice']:.4f} | "
                f"lr {lr_now:.2e}"
            )

            save(os.path.join(checkpoint_dir, "last_model.pth"), epoch, val_bce=val["bce"], val_mse=val["mse"])
            if val_loss < best_val:
                best_val       = val_loss
                no_improve     = 0
                row["is_best"] = True
                save(os.path.join(checkpoint_dir, "best_model.pth"), epoch,
                     train_loss=train_loss, val_loss=val_loss, val_bce=val["bce"], val_mse=val["mse"],
                     val_dice_loss=val["dice_loss"], dice=val["dice"])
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
