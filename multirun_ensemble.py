import csv
import json
import os
import subprocess
import sys
from comet_settings import COMET_ENV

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
CHANNELS      = "16,32,64,128,256"
EPOCHS        = 500
PATIENCE      = 30
DATA          = "crop"   # "resize" (dataloaderV2) or "crop" (dataloader_crop)


PRETRAINED = {
    "resize": os.path.join("checkpoints",
                           "unet_lr0.0001_batch8_dropout0.3_res2_ch16x32x64x128x256",
                           "best_model.pth"),
    "crop":   os.path.join("checkpoints",
                           "unet_crop_lr0.0001_batch8_dropout0.3_res2_ch16x32x64x128x256_ce",
                           "best_model.pth"),
}[DATA]
if not os.path.exists(PRETRAINED):
    sys.exit(f"Pretrained checkpoint not found: {PRETRAINED}")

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


print(f"Deep ensemble: {len(ANNOTATORS)} annotator models")

for i, annotator in enumerate(ANNOTATORS):
    ch_name  = CHANNELS.replace(",", "x")
    run_id   = f"ensemble_{'crop_' if DATA == 'crop' else ''}{annotator}"
    exp_name = (
        f"ensemble_{annotator}"
        f"_unet{'_crop' if DATA == 'crop' else ''}_lr{LR}_batch{BATCH}"
        f"_dropout{DROPOUT}_res{NUM_RES_UNITS}_ch{ch_name}_ce"
    )

    print(f"\n[{i+1}/{len(ANNOTATORS)}] {annotator}")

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
        "--pretrained_path", PRETRAINED,
    ]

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
