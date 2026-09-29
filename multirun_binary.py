import itertools
import csv
import json
import os
import subprocess
import sys

# -------------------------------------------------
# Search space — mirroring multiclass multirun
# -------------------------------------------------
learning_rate = 1e-4
betas         = [1]
latent_dims   = [8]

jobs = list(itertools.product(betas, latent_dims))

metrics_dir      = "multirun_binary_metrics"
tensorboard_root = os.path.join(metrics_dir, "tensorboard")
summary_path     = os.path.join(metrics_dir, "all_runs_summary.csv")
os.makedirs(metrics_dir, exist_ok=True)
os.makedirs(tensorboard_root, exist_ok=True)

summary_fieldnames = [
    "run_id", "experiment", "organ", "epoch",
    "lr", "beta", "latent",
    "train_loss", "val_loss", "val_dice",
]


def append_summary_row(row):
    file_exists = os.path.exists(summary_path)
    with open(summary_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow({k: row.get(k) for k in summary_fieldnames})


print(f"Total experiments: {len(jobs)}")

for i, (beta, latent_dim) in enumerate(jobs):

    run_id   = f"run_{i+1:03d}"
    exp_name = f"urethra_lr{learning_rate}_beta{beta}_latent{latent_dim}"
    tensorboard_dir = os.path.join(tensorboard_root, f"{run_id}_{exp_name}")

    print(f"\n[{i+1}/{len(jobs)}] {exp_name}")

    cmd = [
        sys.executable, "train_ProbUnet.py",
        "--organ",           "urethra",
        "--lr",              str(learning_rate),
        "--beta",            str(beta),
        "--latent",          str(latent_dim),
        "--epochs",          "500",
        "--patience",        "30",
        "--run_id",          run_id,
        "--metrics_dir",     metrics_dir,
        "--tensorboard_dir", tensorboard_dir,
    ]

    env = os.environ.copy()
    env["COMET_API_KEY"]      = "***REMOVED***"
    env["COMET_PROJECT_NAME"] = "lundprobe"
    env["COMET_WORKSPACE"]    = "gurra41"

    result = subprocess.run(cmd, env=env)

    if result.returncode != 0:
        print(f"  FAILED (exit {result.returncode}) — skipping summary row.")
        continue

    best_metrics_path = os.path.join(metrics_dir, f"{exp_name}_best_metrics.json")
    if not os.path.exists(best_metrics_path):
        print(f"  No best_metrics file found — skipping.")
        continue

    with open(best_metrics_path) as f:
        best = json.load(f)

    append_summary_row(best)
    print(f"  Done. val_dice={best.get('val_dice', '?'):.4f}  -> {summary_path}")

print(f"\nAll done. Results in {summary_path}")
