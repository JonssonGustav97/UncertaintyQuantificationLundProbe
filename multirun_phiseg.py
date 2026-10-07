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
# Every other option is passed on to train_PHiSeg.py (e.g. --no_amp).
_cli = argparse.ArgumentParser()
_cli.add_argument("--organs", nargs="+", default=["prostate", "urethra"], choices=ORGAN_CHOICES)
# KL weighting, to get more diverse samples (closer to the annotators' disagreement):
#   --betas            overall KL weight; several values = one run each
#   --kl_level_bases   KL of latent level l weighted base**l (l = 0 finest). The original
#                      uses 4, which makes the coarsest of 3 levels 16x as expensive and
#                      suppresses global size/shape variation; 1 weights all levels equally.
_cli.add_argument("--betas", nargs="+", type=float, default=[2.0])
_cli.add_argument("--kl_level_bases", nargs="+", type=float, default=[1.0])
# Architecture: 6 resolution levels with 4 latent levels keeps the three latent grids of
# the earlier model (64x64x16, 32x32x8, 16x16x4) and adds a nearly global one (8x8x2) for
# whole-gland size/shape. ~10 GB at batch 1, same speed (measured on the RTX 4090).
_cli.add_argument("--channels", nargs="+", default=["16,32,64,128,256,256"])
_cli.add_argument("--latent_levels", nargs="+", type=int, default=[4])
cli, passthrough = _cli.parse_known_args()

# -------------------------------------------------
# Search space
# -------------------------------------------------
learning_rate    = 1e-4
betas            = cli.betas
latent_levels    = cli.latent_levels
zdims            = [2]
channels_options = cli.channels
data_options     = ["crop"]
kl_warmup        = 0
deep_supervision = True
layout           = "original"
kl_level_bases   = cli.kl_level_bases

jobs = list(itertools.product(
    cli.organs, kl_level_bases, betas, latent_levels, zdims, channels_options, data_options,
))

metrics_dir      = "multirun_metrics"
tensorboard_root = os.path.join(metrics_dir, "tensorboard")
summary_path     = os.path.join(metrics_dir, "all_runs_summary_phiseg.csv")
os.makedirs(metrics_dir, exist_ok=True)
os.makedirs(tensorboard_root, exist_ok=True)

summary_fieldnames = [
    "run_id", "experiment", "epoch",
    "lr", "beta", "latent_levels", "zdim", "channels",
    "train_loss", "val_loss",
    "dice_prostate", "dice_rectum", "dice_urethra", "dice_mean",
    "val_kl", "sample_div_prostate", "sample_div_urethra",
]


def append_summary_row(row):
    file_exists = os.path.exists(summary_path)
    with open(summary_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow({k: row.get(k) for k in summary_fieldnames})


print(f"Total experiments: {len(jobs)}")

for i, (organ, kl_level_base, beta, n_levels, zdim, channels, data) in enumerate(jobs):

    run_id   = f"phiseg_{data}{exp_tag(organ)}_run_{i+1:03d}"
    ch_name  = channels.replace(",", "x")
    # Must match exp_name in train_PHiSeg.py, which names the best-metrics file.
    exp_name = (
        f"phiseg{'_crop' if data == 'crop' else ''}{exp_tag(organ)}"
        f"_lr{learning_rate}_beta{float(beta)}_L{n_levels}_z{zdim}"
        f"_ch{ch_name}{'_ds' if deep_supervision else ''}"
        f"{f'_orig_klb{kl_level_base:g}' if layout == 'original' else ''}"
    )
    tensorboard_dir = os.path.join(tensorboard_root, f"{run_id}_{exp_name}")
    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print(f"\n[{i+1}/{len(jobs)}] {exp_name}")

    cmd = [
        sys.executable, "train_PHiSeg.py",
        "--lr",              str(learning_rate),
        "--beta",            str(beta),
        "--latent_levels",   str(n_levels),
        "--zdim",            str(zdim),
        "--channels",        channels,
        "--data",            data,
        "--epochs",          "500",
        "--patience",        "30",
        "--run_id",          run_id,
        "--metrics_dir",     metrics_dir,
        "--tensorboard_dir", tensorboard_dir,
        "--run_stamp",       run_stamp,
        "--kl_warmup",       str(kl_warmup),
        "--layout",          layout,
        "--kl_level_base",   str(kl_level_base),
        "--organ",           organ,
    ]
    if not deep_supervision:
        cmd.append("--no_deep_sup")
    # Anything else given to this script is passed on, e.g. `--no_amp`.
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
