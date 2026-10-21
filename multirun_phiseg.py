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

_cli = argparse.ArgumentParser()
_cli.add_argument("--organs", nargs="+", default=["prostate", "urethra"], choices=ORGAN_CHOICES)
_cli.add_argument("--betas", nargs="+", type=float, default=[2.0])
_cli.add_argument("--kl_level_bases", nargs="+", type=float, default=[4.0])   # as the original PHiSeg
# 3 latent levels on 5 resolution levels: every L3 run beat the L4 runs
# (16,32,64,128,256,256 / 4 latent levels) on the 5 test patients, on every
# overlap and uncertainty metric.
_cli.add_argument("--channels", nargs="+", default=["32,64,128,256,512"])
_cli.add_argument("--latent_levels", nargs="+", type=int, default=[3])
# Latent dimensions per level: 2 as the original PHiSeg; more gives the samples
# room to differ (the L3 b2 k4 model's spread is too small: bias ~0.74).
_cli.add_argument("--zdims", nargs="+", type=int, default=[2])
# checkpoints/<exp_name>/<run_stamp>/last.pth of an interrupted run: the job with
# that exp_name continues from it instead of starting over; the others run as usual.
_cli.add_argument("--resume", type=str, default=None)
cli, passthrough = _cli.parse_known_args()

resume_exp = resume_stamp = None
if cli.resume:
    resume_dir = os.path.dirname(os.path.abspath(cli.resume))
    resume_stamp = os.path.basename(resume_dir)
    resume_exp = os.path.basename(os.path.dirname(resume_dir))

# -------------------------------------------------
# Search space
# -------------------------------------------------
learning_rate    = 1e-4
betas            = cli.betas
latent_levels    = cli.latent_levels
zdims            = cli.zdims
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
    "val_ged", "selected_on",
]


def append_summary_row(row):
    file_exists = os.path.exists(summary_path)
    if file_exists:
        # Written before new columns existed: rewrite with the current header.
        with open(summary_path, newline="") as f:
            old = list(csv.DictReader(f))
        if old and not set(summary_fieldnames) <= set(old[0]):
            with open(summary_path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=summary_fieldnames, extrasaction="ignore")
                w.writeheader()
                w.writerows(old)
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
    resuming = exp_name == resume_exp
    # A resumed run keeps its stamp (train_PHiSeg.py takes it from the checkpoint),
    # so the best-metrics file is found below.
    run_stamp = resume_stamp if resuming else datetime.now().strftime("%Y%m%d_%H%M%S")

    print(f"\n[{i+1}/{len(jobs)}] {exp_name}" + (f"  (resuming {cli.resume})" if resuming else ""))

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
    if resuming:
        cmd += ["--resume", cli.resume]
    # Anything else given to this script is passed on, e.g. `--no_amp`.
    cmd += passthrough

    env = os.environ.copy()
    env.update(COMET_ENV)

    result = subprocess.run(cmd, env=env)

    if result.returncode != 0:
        print(f"  FAILED (exit {result.returncode}) — skipping summary row.")
        continue

    # The GED-selected checkpoint (best_ged_model.pth) when there is one, else
    # the val-loss one (multiclass runs).
    best = None
    for kind in ("best_ged", "best"):
        path = os.path.join(metrics_dir, f"{exp_name}_{run_stamp}_{kind}_metrics.json")
        if os.path.exists(path):
            with open(path) as f:
                best = json.load(f)
            best["selected_on"] = "val GED" if kind == "best_ged" else "val loss"
            break
    if best is None:
        print(f"  No best metrics file found — skipping.")
        continue

    append_summary_row(best)
    print(
        f"  Done. "
        f"P={best.get('dice_prostate','?'):.4f}  "
        f"R={best.get('dice_rectum','?'):.4f}  "
        f"U={best.get('dice_urethra','?'):.4f}  "
        f"-> {summary_path}"
    )

print(f"\nAll done. Results in {summary_path}")
