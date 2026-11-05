# Uncertainty quantification for inter-observer variability in prostate MRI segmentation

Code for training and running the seven uncertainty quantification methods in
*Evaluating uncertainty quantification methods for modeling inter-observer variability in radiotherapy segmentation*,
and for the bootstrap oracle that the methods are compared against.

| Method | Training script | Prediction (`--methods`) |
|---|---|---|
| Baseline U-Net | `training/train_UNet.py` (dropout 0) | `baseline` |
| MC-Dropout | `training/train_UNet.py` (dropout 0.1) | `mcd` |
| Test-time augmentation | the baseline network | `tta` |
| Conditional Ensemble | `training/train_conditioned_ensemble.py` | `condunet` |
| Probabilistic U-Net | `training/train_ProbabilisticUNet.py` | `probunet` |
| PHiSeg | `training/train_PHiSeg.py` | `phiseg` |
| Flow-SSN | `training/train_FlowSSN.py` | `flowssn` |

One network is trained per organ (prostate, urethra).

## Installation

Python 3.11 or newer. Install PyTorch for your CUDA version first, then the rest:

```bash
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

## Data

The study uses the LUND-PROBE and EURO-PROBE datasets (T2-weighted MRI with prostate and urethra
delineations). They are not included here and must be downloaded separately.

| Folder | Patients | Annotators per patient | Used for |
|---|---|---|---|
| `basePart/` | 432 | 1–4 | training and validation, split 80/20 by patient (seed 42) |
| `extendedPart/` | 35 | 9 | 30 test patients and 5 development patients |

Each patient folder holds the image and one prostate and one urethra mask per annotator:

```
<data folder>/
├── basePart/
│   └── <patient>/MR_StorT2/
│       ├── image.nii.gz
│       ├── mask_prostate_<annotator>.nii.gz
│       └── mask_urethra_<annotator>.nii.gz
└── extendedPart/
    └── <patient>/MR_StorT2/      same files, nine annotators
```

Tell the scripts where the data folder is:

```bash
export LUNDPROBE_ROOT=/path/to/data-folder
```

(or pass `--root_dir`; the default is `data/lund-probe` inside the repository).

**Preprocessing**, done on the fly by `uq/dataloader_crop.py`: every image and mask is resampled to
1 × 1 × 2.5 mm by area averaging and cropped to the central 256 × 256 × 64 voxels. Masks keep their
partial-volume fractions as soft targets. The preprocessed volumes are cached in `monai_cache/`
(change with `LUNDPROBE_CACHE`), so the first epoch is slower than the rest.

## Experiment logging (optional)

Training logs to [Comet](https://www.comet.com) if `COMET_API_KEY` is set (and optionally
`COMET_PROJECT_NAME`, `COMET_WORKSPACE`), either as environment variables or in a file
`comet_settings.py` in the repository root:

```python
COMET_ENV = {"COMET_API_KEY": "...", "COMET_PROJECT_NAME": "...", "COMET_WORKSPACE": "..."}
```

`comet_settings.py` is listed in `.gitignore`; never commit it. Without a key, training runs
without logging.

## Training

Run every command from the repository root, as a module (`python -m`). Each `training/multirun_*.py` script trains one network per
organ with the settings used in the paper and passes any extra option on to the training script.
The trained networks end up in `checkpoints/<run name>/best_model.pth`.

```bash
# Baseline (dropout 0, also used for TTA) and MC-Dropout (dropout 0.1), cross-entropy only
python -m training.multirun_unet --dropouts 0 0.1

# Conditional Ensemble
python -m training.multirun_condunet

# Probabilistic U-Net
python -m training.multirun_probunet

# PHiSeg
python -m training.multirun_phiseg --zdims 6 --betas 2

# Flow-SSN (settings in configs/flowssn_<organ>.toml)
python -m training.train_FlowSSN --organ prostate --epochs 200
python -m training.train_FlowSSN --organ urethra --epochs 200
```

Loss-function experiment, loss = (1 - w) cross-entropy + w Dice loss:

```bash
python -m training.multirun_unet --dropouts 0 0.1 --dice_weights 0.25 0.5 0.75 1
python -m training.multirun_condunet --dice_weights 0.25 0.5 0.75 1
```

## Prediction

`prediction/predict_v2.py` reads `<models_dir>/<method>/<organ>/best_model.pth`, where `<method>` is
`baseline`, `mcd`, `condunet`, `probunet`, `phiseg` or `flowssn` (TTA uses `baseline`). Copy each
trained `best_model.pth` from `checkpoints/` into that layout, then:

```bash
python -m prediction.predict_v2 --methods baseline condunet --models_dir models --out_dir predictions --set test
python -m prediction.predict_v2 --methods mcd tta probunet phiseg flowssn --models_dir models --out_dir predictions --set test --n_samples 50
```

Output: one `predictions/<method>/case_<i>_b0.npz` per test patient, with `prostate_samples` and
`urethra_samples` of shape (samples, H, W, D). `--set test` is the 30 test patients; the five
development patients (`uq/method_io.py`, `DEV_PATIENTS`) are `--set dev`.

## Oracle

`oracle/bootstrap_panel_vs_full.py` computes the oracle reference: per test patient, nine annotators are
drawn with replacement from the nine, and their mean is scored against all nine annotators with
the same metrics as the methods (Soft Dice, CoS, J_w, ECE, ACE, and GED of a consensus mask).
CPU only:

```bash
python -m oracle.bootstrap_panel_vs_full
```

It writes `results/bootstrap_panel_vs_full_{per_case,summary}.csv`.
