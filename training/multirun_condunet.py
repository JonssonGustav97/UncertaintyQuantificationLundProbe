"""Train the Conditional Ensemble (train_conditioned_ensemble.py), one network
per organ and setting, and collect the best validation metrics in
multirun_condunet_metrics/all_runs_summary.csv. Every option not listed below
is passed on to train_conditioned_ensemble.py."""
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
_cli.add_argument("--dropouts", nargs="+", type=float, default=[0.0],
                  help="Dropout values to train (default 0).")
# Loss = (1 - w) * CE + w * soft Dice loss; several values = one run each.
_cli.add_argument("--dice_weights", nargs="+", type=float, default=[0.0],
                  help="Dice loss weights w in [0, 1] to train, e.g. --dice_weights 0.25 0.5 0.75 1 "
                       "(default 0: CE only).")
# As multirun_unet.py: BasicUNet by default; batch 4 (batch 7+ exceeds 2^31
# elements at the top level), on a 24 GB GPU use --batch 2.
_cli.add_argument("--arch", default="basicunet", choices=["unet", "basicunet"])
_cli.add_argument("--batch", type=int, default=4)
cli, passthrough = _cli.parse_known_args()

# -------------------------------------------------
# Search space (as multirun_unet.py)
# -------------------------------------------------
learning_rates   = [1e-3]
batch_sizes      = [cli.batch]
num_res_units    = [0]      # --arch unet only; see multirun_unet.py
channels_options = (["16,64,128,256,512"] if cli.arch == "basicunet"   # as multirun_unet.py
                    else ["32,64,128,256,512"])

jobs = list(itertools.product(
    cli.organs, learning_rates, batch_sizes, cli.dropouts, num_res_units, channels_options,
    cli.dice_weights,
))

metrics_dir  = "multirun_condunet_metrics"
summary_path = os.path.join(metrics_dir, "all_runs_summary.csv")
os.makedirs(metrics_dir, exist_ok=True)

summary_fieldnames = [
    "run_id", "experiment", "epoch",
    "lr", "batch", "dropout", "num_res_units", "channels",
    "train_loss", "val_loss", "val_bce", "val_dice_loss", "dice",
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
    run_id   = f"condunet_crop{exp_tag(organ)}_run_{i+1:03d}"
    ch_name  = channels.replace(",", "x")
    # Must match exp_name in train_conditioned_ensemble.py, which names the best-metrics file.
    exp_name = (
        f"condunet_crop{exp_tag(organ)}"
        f"_lr{lr}_batch{batch}"
        f"_dropout{dropout}"
        f"{'_basic' if cli.arch == 'basicunet' else f'_res{res_units}'}_ch{ch_name}"
        f"_ce_in"                                  # instance norm
        f"{f'_dice{dice_w}' if dice_w > 0 else ''}"
    )

    print(f"\n[{i+1}/{len(jobs)}] {exp_name}")

    cmd = [
        sys.executable, "-m", "training.train_conditioned_ensemble",
        "--lr",            str(lr),
        "--batch",         str(batch),
        "--dropout",       str(dropout),
        "--arch",          cli.arch,
        "--num_res_units", str(res_units),
        "--channels",      channels,
        "--epochs",        "200",              # validation every epoch
        "--patience",      "50",               # stop after 50 epochs without improvement of the val loss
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
