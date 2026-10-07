import argparse
import csv
import json
import os
import subprocess
import sys
from comet_settings import COMET_ENV
from organ_labels import ORGAN_CHOICES, exp_tag

# One ensemble per organ (binary; the prostate whole): by default prostate, then
# urethra. `--organs urethra` runs just one; `--organs multiclass` the old set-up.
# Every other option is passed on to train_ensemble_UNet.py.
_cli = argparse.ArgumentParser()
_cli.add_argument("--organs", nargs="+", default=["prostate", "urethra"], choices=ORGAN_CHOICES)
cli, passthrough = _cli.parse_known_args()

# All annotators found in the dataset
ANNOTATORS = [
    "medstudent_1",
    "medstudent_2",
    "medstudent_3",
    "rad_1",
    "rad_2",
    "radres_1",
    "radres_2",
    "urores_1",
    "urores_2",
]

LR            = 1e-5
BATCH         = 8
DROPOUT       = 0.3
NUM_RES_UNITS = 2
CHANNELS      = "32,64,128,256,512"   # must match the pooled U-Net below
EPOCHS        = 200      # validation every epoch (train_common.py)
PATIENCE      = 50       # epochs without improvement of the val BCE
DATA          = "crop"   # "resize" (dataloaderV2) or "crop" (dataloader_crop)

# The pooled U-Net each member is fine-tuned from: the run of multirun_unet.py
# for the same organ (settings as in multirun_unet.py).
UNET_LR, UNET_BATCH, UNET_DROPOUT = 1e-3, 8, 0.3


def pretrained_for(organ):
    name = (f"unet{'_crop' if DATA == 'crop' else ''}{exp_tag(organ)}"
            f"_lr{UNET_LR}_batch{UNET_BATCH}_dropout{UNET_DROPOUT}"
            f"_res{NUM_RES_UNITS}_ch{CHANNELS.replace(',', 'x')}_ce_in")   # instance norm
    return os.path.join("checkpoints", name, "best_model.pth")


metrics_dir  = "ensemble_metrics"
summary_path = os.path.join(
    metrics_dir, "all_runs_summary_crop.csv" if DATA == "crop" else "all_runs_summary.csv")
os.makedirs(metrics_dir, exist_ok=True)

summary_fieldnames = [
    "run_id", "experiment", "epoch", "annotator",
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


for organ in cli.organs:
    pretrained = pretrained_for(organ)
    if not os.path.exists(pretrained):
        print(f"\n[{organ}] Pretrained U-Net not found: {pretrained}\n"
              f"  Train it first with: python multirun_unet.py --organs {organ}")
        continue
    print(f"\nDeep ensemble [{organ}]: {len(ANNOTATORS)} annotator models, from {pretrained}")

    for i, annotator in enumerate(ANNOTATORS):
        ch_name  = CHANNELS.replace(",", "x")
        run_id   = f"ensemble_{'crop_' if DATA == 'crop' else ''}{organ}_{annotator}"
        # Must match exp_name in train_ensemble_UNet.py.
        exp_name = (
            f"ensemble_{annotator}"
            f"_unet{'_crop' if DATA == 'crop' else ''}{exp_tag(organ)}_lr{LR}_batch{BATCH}"
            f"_dropout{DROPOUT}_res{NUM_RES_UNITS}_ch{ch_name}_ce_in"   # norm of the pretrained U-Net
        )

        print(f"\n[{organ} {i+1}/{len(ANNOTATORS)}] {annotator}")

        cmd = [
            sys.executable, "train_ensemble_UNet.py",
            "--annotator",      annotator,
            "--lr",             str(LR),
            "--batch",          str(BATCH),
            "--dropout",        str(DROPOUT),
            "--num_res_units",  str(NUM_RES_UNITS),
            "--channels",       CHANNELS,
            "--epochs",         str(EPOCHS),
            "--patience",       str(PATIENCE),
            "--run_id",         run_id,
            "--metrics_dir",    metrics_dir,
            "--data",           DATA,
            "--pretrained_path", pretrained,
            "--organ",          organ,
        ]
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
        print(f"  Done. Dice {organ}: {best.get(f'dice_{organ}', float('nan')):.4f}"
              if organ != "multiclass" else
              f"  Done. P={best.get('dice_prostate'):.4f}  R={best.get('dice_rectum'):.4f}  "
              f"U={best.get('dice_urethra'):.4f}")

print(f"\nAll done. Results in {summary_path}")
