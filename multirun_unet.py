import itertools
import csv
import json
import os
import argparse
import subprocess
import sys
from comet_settings import COMET_ENV
from organ_labels import ORGAN_CHOICES, exp_tag

# One network per organ (binary; the prostate whole): by default prostate, then
# urethra. `--organs urethra` runs just one; `--organs multiclass` the old set-up.
# Every other option is passed on to train_UNet.py.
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
#    Batch 4: 1.3e9 elements, 18.4 GB with bf16 - the default (GH200, Arrhenius).
#  - Memory on a 24 GB GPU (RTX 4090): use --batch 2, 0.31 s per step (9.5 GB,
#    0.155 s per volume); batch 4 under train_UNet's 0.9 memory cap makes PyTorch
#    free and re-allocate its cache every few steps (1.25 s per step).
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
# interior at the final bias (P ~0.9); the res2 models have that cap.
num_res_units    = [0]
channels_options = (["16,64,128,256,512"] if cli.arch == "basicunet"   # see batch_sizes
                    else ["32,64,128,256,512"])   # was "16,32,64,128,256"
data_options     = ["crop"]   # "resize" (dataloaderV2) or "crop" (dataloader_crop)

dice_weights     = cli.dice_weights

jobs = list(itertools.product(
    cli.organs, learning_rates, batch_sizes, dropouts, num_res_units, channels_options,
    data_options, dice_weights,
))

metrics_dir  = "multirun_unet_metrics"
summary_path = os.path.join(metrics_dir, "all_runs_summary.csv")
os.makedirs(metrics_dir, exist_ok=True)

summary_fieldnames = [
    "run_id", "experiment", "epoch",
    "lr", "batch", "dropout", "num_res_units", "channels",
    "train_loss", "val_loss",
    "dice_prostate", "dice_rectum", "dice_urethra",
    "dice_weight",
]


def append_summary_row(row):
    exists = os.path.exists(summary_path)
    if exists:
        # Written before new columns existed: rewrite with the current header.
        with open(summary_path, newline="") as f:
            old = list(csv.DictReader(f))
        if old and not set(summary_fieldnames) <= set(old[0]):
            with open(summary_path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=summary_fieldnames, extrasaction="ignore")
                w.writeheader()
                w.writerows(old)
    with open(summary_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=summary_fieldnames)
        if not exists:
            w.writeheader()
        w.writerow({k: row.get(k) for k in summary_fieldnames})


print(f"Total experiments: {len(jobs)}")

for i, (organ, lr, batch, dropout, res_units, channels, data, dice_w) in enumerate(jobs):
    run_id   = f"unet_{data}{exp_tag(organ)}_run_{i+1:03d}"
    ch_name  = channels.replace(",", "x")
    # Must match exp_name in train_UNet.py, which names the best-metrics file.
    exp_name = (
        f"unet{'_crop' if data == 'crop' else ''}{exp_tag(organ)}"
        f"_lr{lr}_batch{batch}"
        f"_dropout{dropout}"
        f"{'_basic' if cli.arch == 'basicunet' else f'_res{res_units}'}_ch{ch_name}"
        f"_ce_in"                                  # instance norm
        f"{f'_dice{dice_w}' if dice_w > 0 else ''}"
    )

    print(f"\n[{i+1}/{len(jobs)}] {exp_name}")

    cmd = [
        sys.executable, "train_UNet.py",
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
        "--data",          data,
        "--organ",         organ,
        "--dice_weight",   str(dice_w),
    ]
    # Anything else given to this script is passed on, e.g. `--root_dir ...`.
    cmd += passthrough

    env = os.environ.copy()
    env.update(COMET_ENV)

    result = subprocess.run(cmd, env=env)

    if result.returncode != 0:
        print(f"  FAILED (exit {result.returncode}) — skipping.")
        continue

    best_path = os.path.join(metrics_dir, f"{exp_name}_best_metrics.json")
    if not os.path.exists(best_path):
        print("  No best metrics file — skipping.")
        continue

    with open(best_path) as f:
        best = json.load(f)

    append_summary_row(best)
    print(
        f"  Done. "
        f"P={best.get('dice_prostate', '?'):.4f}  "
        f"R={best.get('dice_rectum', '?'):.4f}  "
        f"U={best.get('dice_urethra', '?'):.4f}"
    )

print(f"\nAll done. Results in {summary_path}")
