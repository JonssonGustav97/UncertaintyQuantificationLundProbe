import argparse
import itertools
import csv
import json
import os
import subprocess
import sys
from datetime import datetime
from comet_settings import COMET_ENV
from organ_labels import ORGAN_CHOICES, exp_tag

# One network per organ (binary; the prostate whole): by default prostate, then
# urethra. `--organs urethra` runs just one; `--organs multiclass` the old set-up.
# Every other option is passed on to train_multiclass_ProbUnet.py.
_cli = argparse.ArgumentParser()
_cli.add_argument("--organs", nargs="+", default=["prostate", "urethra"], choices=ORGAN_CHOICES)
cli, passthrough = _cli.parse_known_args()

# -------------------------------------------------
# Search space
# -------------------------------------------------
learning_rate    = 1e-4
betas            = [1]
latent_dims      = [8]
convs_fcombs     = [12]
channels_options = ["32,64,128,256,512"]   # as the latest ProbUNet runs and the U-Nets
data_options     = ["crop"]   # "resize" (dataloaderV2) or "crop" (dataloader_crop)
kl_warmup        = 10

jobs = list(itertools.product(
    cli.organs, betas, latent_dims, convs_fcombs, channels_options, data_options,
))

metrics_dir      = "multirun_metrics"
tensorboard_root = os.path.join(metrics_dir, "tensorboard")
# Separate from the older all_runs_summary.csv, whose columns differ (fg_weight).
summary_path     = os.path.join(metrics_dir, "all_runs_summary_ce.csv")
os.makedirs(metrics_dir, exist_ok=True)
os.makedirs(tensorboard_root, exist_ok=True)

summary_fieldnames = [
    "run_id", "experiment", "epoch",
    "lr", "beta", "latent", "convs_fcomb", "channels",
    "train_loss", "val_loss",
    "dice_prostate", "dice_rectum", "dice_urethra", "dice_mean",
]


def append_summary_row(row):
    file_exists = os.path.exists(summary_path)
    with open(summary_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow({k: row.get(k) for k in summary_fieldnames})


print(f"Total experiments: {len(jobs)}")

for i, (organ, beta, latent_dim, convs_fcomb, channels, data) in enumerate(jobs):

    run_id   = f"probunet_{data}{exp_tag(organ)}_run_{i+1:03d}"
    ch_name  = channels.replace(",", "x")
    # Must match exp_name in train_multiclass_ProbUnet.py, which names the best-metrics
    # file (beta is a float there, e.g. 1.0).
    exp_name = (
        f"probunet{'_crop' if data == 'crop' else ''}{exp_tag(organ)}"
        f"_lr{learning_rate}_beta{float(beta)}_latent{latent_dim}"
        f"_fcomb{convs_fcomb}_ch{ch_name}_ce"
    )
    tensorboard_dir = os.path.join(tensorboard_root, f"{run_id}_{exp_name}")
    # Gives each run its own checkpoint folder and metrics files.
    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print(f"\n[{i+1}/{len(jobs)}] {exp_name}")

    cmd = [
        sys.executable, "train_multiclass_ProbUnet.py",
        "--lr",              str(learning_rate),
        "--beta",            str(beta),
        "--latent",          str(latent_dim),
        "--convs_fcomb",     str(convs_fcomb),
        "--channels",        channels,
        "--data",            data,
        "--epochs",          "500",
        "--patience",        "30",
        "--run_id",          run_id,
        "--metrics_dir",     metrics_dir,
        "--tensorboard_dir", tensorboard_dir,
        "--run_stamp",       run_stamp,
        "--kl_warmup",       str(kl_warmup),
        "--organ",           organ,
    ]
    cmd += passthrough

    env = os.environ.copy()
    env.update(COMET_ENV)

    result = subprocess.run(cmd, env=env)

    if result.returncode != 0:
        print(f"  FAILED (exit {result.returncode}) — skipping summary row.")
        continue

    best_metrics_path = os.path.join(metrics_dir, f"{exp_name}_{run_stamp}_best_metrics.json")
    if not os.path.exists(best_metrics_path):
        print(f"  No best_metrics file found — skipping.")
        continue

    with open(best_metrics_path) as f:
        best = json.load(f)

    append_summary_row(best)
    print(
        f"  Done. "
        f"P={best.get('dice_prostate','?'):.4f}  "
        f"R={best.get('dice_rectum','?'):.4f}  "
        f"U={best.get('dice_urethra','?'):.4f}  "
        f"-> {summary_path}"
    )

print(f"\nAll done. Results in {summary_path}")
