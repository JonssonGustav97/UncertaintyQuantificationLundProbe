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
# Original PHiSeg size: 7 resolution levels (32, 64, 128, 192, ...), latents
# on the 5 coarsest (64x64x16 down to 4x4x1). ~21 GB in bf16 at 256x256x64.
# The previous setting, with the other methods' channels:
#     latent_levels = [3]; channels_options = ["16,32,64,128,256"]
latent_levels    = [5]
zdims            = [2]
channels_options = ["32,64,128,192,192,192,192"]
data_options     = ["crop"]   # "resize" (dataloaderV2) or "crop" (dataloader_crop)
kl_warmup        = 0          # epochs for beta to ramp from 0 to its value
deep_supervision = True
layout           = "original" # "original" (as PHiSeg-code) or "finest" (first version)
kl_level_base    = 4.0        # KL of latent level l weighted base**l (original: 4)

jobs = list(itertools.product(
    betas, latent_levels, zdims, channels_options, data_options,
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
    "val_kl", "sample_div_prostate",
]


def append_summary_row(row):
    file_exists = os.path.exists(summary_path)
    with open(summary_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow({k: row.get(k) for k in summary_fieldnames})


print(f"Total experiments: {len(jobs)}")

for i, (beta, n_levels, zdim, channels, data) in enumerate(jobs):

    run_id   = f"phiseg_{data}_run_{i+1:03d}"
    ch_name  = channels.replace(",", "x")
    # Must match exp_name in train_PHiSeg.py, which names the best-metrics file.
    exp_name = (
        f"phiseg{'_crop' if data == 'crop' else ''}"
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
    ]
    if not deep_supervision:
        cmd.append("--no_deep_sup")
    # Anything given to this script is passed on, e.g. `python multirun_phiseg.py --no_amp`.
    cmd += sys.argv[1:]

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
