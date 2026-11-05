"""Train the Probabilistic U-Net (train_ProbabilisticUNet.py), one network per
organ, and collect the best validation metrics in
multirun_metrics/all_runs_summary_ce.csv. Every option not listed below is
passed on to train_ProbabilisticUNet.py."""
import argparse
import csv
import itertools
import json
import os
import subprocess
import sys
from datetime import datetime

try:   # Comet credentials, kept out of git; without the file COMET_* come from the environment
    from comet_settings import COMET_ENV
except ImportError:
    COMET_ENV = {}
from uq.organ_labels import ORGAN_CHOICES, exp_tag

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
channels_options = ["32,64,128,256,512"]
kl_warmup        = 10

jobs = list(itertools.product(
    cli.organs, betas, latent_dims, convs_fcombs, channels_options,
))

metrics_dir      = "multirun_metrics"
tensorboard_root = os.path.join(metrics_dir, "tensorboard")
summary_path     = os.path.join(metrics_dir, "all_runs_summary_ce.csv")
os.makedirs(metrics_dir, exist_ok=True)
os.makedirs(tensorboard_root, exist_ok=True)

summary_fieldnames = [
    "run_id", "experiment", "epoch",
    "lr", "beta", "latent", "convs_fcomb", "channels",
    "train_loss", "val_loss", "dice",
]


def append_summary_row(row):
    file_exists = os.path.exists(summary_path)
    with open(summary_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow({k: row.get(k) for k in summary_fieldnames})


print(f"Total experiments: {len(jobs)}")

for i, (organ, beta, latent_dim, convs_fcomb, channels) in enumerate(jobs):

    run_id   = f"probunet_crop{exp_tag(organ)}_run_{i+1:03d}"
    ch_name  = channels.replace(",", "x")
    # Must match exp_name in train_ProbabilisticUNet.py, which names the best-metrics
    # file (beta is a float there, e.g. 1.0).
    exp_name = (
        f"probunet_crop{exp_tag(organ)}"
        f"_lr{learning_rate}_beta{float(beta)}_latent{latent_dim}"
        f"_fcomb{convs_fcomb}_ch{ch_name}_ce"
    )
    tensorboard_dir = os.path.join(tensorboard_root, f"{run_id}_{exp_name}")
    # Gives each run its own checkpoint folder and metrics files.
    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print(f"\n[{i+1}/{len(jobs)}] {exp_name}")

    cmd = [
        sys.executable, "-m", "training.train_ProbabilisticUNet",
        "--lr",              str(learning_rate),
        "--beta",            str(beta),
        "--latent",          str(latent_dim),
        "--convs_fcomb",     str(convs_fcomb),
        "--channels",        channels,
        "--epochs",          "200",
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
        print(f"  FAILED (exit {result.returncode}); skipping summary row.")
        continue

    best_metrics_path = os.path.join(metrics_dir, f"{exp_name}_{run_stamp}_best_metrics.json")
    if not os.path.exists(best_metrics_path):
        print("  No best_metrics file found; skipping.")
        continue

    with open(best_metrics_path) as f:
        best = json.load(f)

    append_summary_row(best)
    print(f"  Done. Dice {best.get('dice', float('nan')):.4f} -> {summary_path}")

print(f"\nAll done. Results in {summary_path}")
