"""Train the U-Nets (baseline / TTA: dropout 0, MC-Dropout: dropout 0.1) with
train_UNet.py, one network per organ and setting, and collect the best
validation metrics in multirun_unet_metrics/all_runs_summary.csv.
Every option not listed below is passed on to train_UNet.py."""
import argparse
import csv
import itertools
import json
import os
import subprocess
import sys

try:   # Comet credentials, kept out of git; without the file COMET_* come from the environment
    from comet_settings import COMET_ENV
except ImportError:
    COMET_ENV = {}
from uq.organ_labels import ORGAN_CHOICES, exp_tag

_cli = argparse.ArgumentParser()
_cli.add_argument("--organs", nargs="+", default=["prostate", "urethra"], choices=ORGAN_CHOICES)
_cli.add_argument("--dropouts", nargs="+", type=float, default=None,
                  help="Dropout values to train, e.g. --dropouts 0 0.1 (default: the list below).")
# Loss = (1 - w) * CE + w * soft Dice loss; several values = one run each.
_cli.add_argument("--dice_weights", nargs="+", type=float, default=[0.0],
                  help="Dice loss weights w in [0, 1] to train, e.g. --dice_weights 0 0.25 0.5 "
                       "(default 0: CE only).")
# basicunet: MONAI BasicUNet, without UNet's checkerboard (kernel 3 / stride 2
# upsampling) and its capped output (see train_common.build_seg_net).
_cli.add_argument("--arch", default="basicunet", choices=["unet", "basicunet"])
# BasicUNet runs its convs at full resolution, which caps the batch twice:
#  - Size: its top level holds batch x 80 x 256 x 256 x 64 values (64 upsampled +
#    16 skip channels); from batch 7 on that is over 2^31 elements and the
#    backward pass fails ("input tensor must fit into 32-bit index math").
#  - Memory on a 24 GB GPU: use --batch 2.
_cli.add_argument("--batch", type=int, default=4)
cli, passthrough = _cli.parse_known_args()

# -------------------------------------------------
# Search space
# -------------------------------------------------
learning_rates   = [1e-3]
batch_sizes      = [cli.batch]
dropouts         = cli.dropouts if cli.dropouts is not None else [0.0, 0.1]
# --arch unet only. 0: MONAI's top layer is then a plain conv. With residual
# units it ends in norm + ReLU on the 2 output channels, which caps the prostate
# interior at the final bias (P ~0.9).
num_res_units    = [0]
channels_options = (["16,64,128,256,512"] if cli.arch == "basicunet"   # see batch_sizes
                    else ["32,64,128,256,512"])
dice_weights     = cli.dice_weights

jobs = list(itertools.product(
    cli.organs, learning_rates, batch_sizes, dropouts, num_res_units, channels_options,
    dice_weights,
))

metrics_dir  = "multirun_unet_metrics"
summary_path = os.path.join(metrics_dir, "all_runs_summary.csv")
os.makedirs(metrics_dir, exist_ok=True)

summary_fieldnames = [
    "run_id", "experiment", "epoch",
    "lr", "batch", "dropout", "num_res_units", "channels",
    "train_loss", "val_loss", "dice",
    "dice_weight",
]


def append_summary_row(row):
    exists = os.path.exists(summary_path)
    with open(summary_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=summary_fieldnames)
        if not exists:
            w.writeheader()
        w.writerow({k: row.get(k) for k in summary_fieldnames})


print(f"Total experiments: {len(jobs)}")

for i, (organ, lr, batch, dropout, res_units, channels, dice_w) in enumerate(jobs):
    run_id   = f"unet_crop{exp_tag(organ)}_run_{i+1:03d}"
    ch_name  = channels.replace(",", "x")
    # Must match exp_name in train_UNet.py, which names the best-metrics file.
    exp_name = (
        f"unet_crop{exp_tag(organ)}"
        f"_lr{lr}_batch{batch}"
        f"_dropout{dropout}"
        f"{'_basic' if cli.arch == 'basicunet' else f'_res{res_units}'}_ch{ch_name}"
        f"_ce_in"                                  # instance norm
        f"{f'_dice{dice_w}' if dice_w > 0 else ''}"
    )

    print(f"\n[{i+1}/{len(jobs)}] {exp_name}")

    cmd = [
        sys.executable, "-m", "training.train_UNet",
        "--lr",            str(lr),
        "--batch",         str(batch),
        "--dropout",       str(dropout),
        "--arch",          cli.arch,
        "--num_res_units", str(res_units),
        "--channels",      channels,
        "--epochs",        "200",              # validation every epoch (BCE vs rater mean),
        "--patience",      "50",               # stop after 50 epochs without improvement
        "--run_id",        run_id,
        "--metrics_dir",   metrics_dir,
        "--organ",         organ,
        "--dice_weight",   str(dice_w),
    ]
    # Anything else given to this script is passed on, e.g. `--root_dir ...`.
    cmd += passthrough

    env = os.environ.copy()
    env.update(COMET_ENV)

    result = subprocess.run(cmd, env=env)

    if result.returncode != 0:
        print(f"  FAILED (exit {result.returncode}); skipping.")
        continue

    best_path = os.path.join(metrics_dir, f"{exp_name}_best_metrics.json")
    if not os.path.exists(best_path):
        print("  No best metrics file; skipping.")
        continue

    with open(best_path) as f:
        best = json.load(f)

    append_summary_row(best)
    print(f"  Done. epoch {best.get('epoch')}  val loss {best.get('val_loss'):.5f}  "
          f"Dice {best.get('dice', float('nan')):.4f}")

print(f"\nAll done. Results in {summary_path}")
