import itertools
import csv
import json
import os
import subprocess
import sys
from datetime import datetime
from comet_settings import COMET_ENV

# -------------------------------------------------
# Search space
# -------------------------------------------------
learning_rate    = 1e-4
betas            = [1]
latent_dims      = [8]
convs_fcombs     = [12]
channels_options = ["16,32,64,128,256"]   # same as the UNet
data_options     = ["crop"]   # "resize" (dataloaderV2) or "crop" (dataloader_crop)
kl_warmup        = 10         # epochs for beta to ramp from 0 to its value

jobs = list(itertools.product(
    betas, latent_dims, convs_fcombs, channels_options, data_options,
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

for i, (beta, latent_dim, convs_fcomb, channels, data) in enumerate(jobs):

    run_id   = f"probunet_{data}_run_{i+1:03d}"
    ch_name  = channels.replace(",", "x")
    # Must match exp_name in train_multiclass_ProbUnet.py, which names the best-metrics file.
    exp_name = (
        f"probunet{'_crop' if data == 'crop' else ''}"
        f"_lr{learning_rate}_beta{beta}_latent{latent_dim}"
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
    ]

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
