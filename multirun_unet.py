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
cli, passthrough = _cli.parse_known_args()

# -------------------------------------------------
# Search space
# -------------------------------------------------
learning_rates   = [1e-3]                    # DrDryg: AdamW 1e-3, cosine (train_common.py)
batch_sizes      = [8]
dropouts         = cli.dropouts if cli.dropouts is not None else [0.3]
num_res_units    = [2]
channels_options = ["32,64,128,256,512"]   # was "16,32,64,128,256"
data_options     = ["crop"]   # "resize" (dataloaderV2) or "crop" (dataloader_crop)

jobs = list(itertools.product(
    cli.organs, learning_rates, batch_sizes, dropouts, num_res_units, channels_options,
    data_options,
))

metrics_dir  = "multirun_unet_metrics"
summary_path = os.path.join(metrics_dir, "all_runs_summary.csv")
os.makedirs(metrics_dir, exist_ok=True)

summary_fieldnames = [
    "run_id", "experiment", "epoch",
    "lr", "batch", "dropout", "num_res_units", "channels",
    "train_loss", "val_loss",
    "dice_prostate", "dice_rectum", "dice_urethra",
]


def append_summary_row(row):
    exists = os.path.exists(summary_path)
    with open(summary_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=summary_fieldnames)
        if not exists:
            w.writeheader()
        w.writerow({k: row.get(k) for k in summary_fieldnames})


print(f"Total experiments: {len(jobs)}")

for i, (organ, lr, batch, dropout, res_units, channels, data) in enumerate(jobs):
    run_id   = f"unet_{data}{exp_tag(organ)}_run_{i+1:03d}"
    ch_name  = channels.replace(",", "x")
    # Must match exp_name in train_UNet.py, which names the best-metrics file.
    exp_name = (
        f"unet{'_crop' if data == 'crop' else ''}{exp_tag(organ)}"
        f"_lr{lr}_batch{batch}"
        f"_dropout{dropout}_res{res_units}_ch{ch_name}"
        f"_ce_in"                                  # instance norm
    )

    print(f"\n[{i+1}/{len(jobs)}] {exp_name}")

    cmd = [
        sys.executable, "train_UNet.py",
        "--lr",            str(lr),
        "--batch",         str(batch),
        "--dropout",       str(dropout),
        "--num_res_units", str(res_units),
        "--channels",      channels,
        "--epochs",        "200",              # validation every epoch (BCE vs rater mean),
        "--patience",      "50",               # stop after 50 epochs without improvement
        "--run_id",        run_id,
        "--metrics_dir",   metrics_dir,
        "--data",          data,
        "--organ",         organ,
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
