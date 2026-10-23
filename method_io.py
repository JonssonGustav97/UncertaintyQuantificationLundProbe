"""Shared method configuration, patient sets, variance maps and prediction loading.

Paths are resolved against this file's location, so the scripts behave the same
whether run from the repository root or from scripts/.
"""

import os

import numpy as np

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))

root_dir = r"F:\dataset\LundProbe\lund-probe"

ORGANS = ["prostate", "urethra"]

# The 35 test patients: these five were used during development (method
# choices, figures); the other 30 are the final test set.
DEV_PATIENTS = ("newAcq_250d6075dd465a1a", "newAcq_433a8d44fddd5b7f", "newAcq_4a136e8fe320bd13",
                "newAcq_a2d24552f65c899e", "newAcq_e8b9b3930e9aa8f4")

# Results folder of each patient set (results_arrhenius/<folder>) and the suffix
# of its tables; the final test set gets the plain names.
_RESULTS = os.path.join(SCRIPTS_DIR, "results_arrhenius")
EVAL_SETS = {"test": ("eval_test30", ""), "dev": ("eval_all_methods", "_dev5"),
             "all": ("eval_all35", "_all35")}


def eval_dir(patient_set):
    return os.path.join(_RESULTS, EVAL_SETS[patient_set][0])


def sweep_eval_name(patient_set):
    """Folder of the per-Dice-weight evaluations, unet_dice/dice<w>/<name>/:
    'eval' for the development patients, else the set's folder name."""
    return "eval" if patient_set == "dev" else EVAL_SETS[patient_set][0]


# Predictions of the chosen models: the U-Net family at Dice loss weight 0,
# PHiSeg with zdim 6 and beta 2.
DEFAULT_PRED_DIRS = {
    **{m: os.path.join(_RESULTS, "unet_dice", "dice0", "predictions", m)
       for m in ("baseline", "mcd", "tta", "condunet")},
    "probunet": os.path.join(_RESULTS, "probabilistic", "predictions", "probunet"),
    "phiseg":   os.path.join(_RESULTS, "probabilistic", "predictions", "phiseg_z6_b2"),
    "flowssn":  os.path.join(_RESULTS, "probabilistic", "predictions", "flowssn"),
}
# $PREDICTIONS_ROOT points every method at <root>/<method> instead (e.g. the
# predictions of one Dice weight, written with predict_v2.py --out_dir).
PREDICTIONS_ROOT = os.environ.get("PREDICTIONS_ROOT")


def _pred_dir(name):
    return os.path.join(PREDICTIONS_ROOT, name) if PREDICTIONS_ROOT else DEFAULT_PRED_DIRS[name]


# Predictions from predict_v2.py (1 x 1 x 2.5 mm, central 256 x 256 x 64),
# evaluated against dataloader_crop's test set.
METHODS = {
    "baseline":  {"pred_dir": _pred_dir("baseline"), "title_prefix": "Baseline "},
    "mcd":       {"pred_dir": _pred_dir("mcd"),      "title_prefix": "MCD "},
    "tta":       {"pred_dir": _pred_dir("tta"),      "title_prefix": "TTA "},
    "condunet":  {"pred_dir": _pred_dir("condunet"), "title_prefix": "Cond. ensemble "},
    "probunet":  {"pred_dir": _pred_dir("probunet"), "title_prefix": "ProbUNet "},
    "phiseg":    {"pred_dir": _pred_dir("phiseg"),   "title_prefix": "PHiSeg "},
    "flowssn":   {"pred_dir": _pred_dir("flowssn"),  "title_prefix": "Flow-SSN "},
}


# ---------------------------------------------------------------
# Voxel-wise variance maps, used by every metric and figure that compares
# uncertainty with the annotators:
#   annotators        n/(n-1) t(1-t)            t = mean of the n annotators' masks
#   baseline          p(1-p)                    one deterministic prediction
#   mcd               mean_s p_s(1-p_s)         aleatoric part of the N dropout passes
#   sample methods    N/(N-1) pbar(1-pbar)      pbar = mean of the N samples
# The N/(N-1) factor is the unbiased (sample) variance of N Bernoulli draws.
# ---------------------------------------------------------------
NO_CORRECTION = {"baseline"}
ALEATORIC_ONLY = {"mcd"}


def unbiased_factor(n):
    """n/(n-1); 1 for a single draw, which has no sample-variance estimate."""
    return n / (n - 1) if n > 1 else 1.0


def annotator_variance(masks):
    """masks: (n, ...) annotators' masks (voxel fractions) -> n/(n-1) t(1-t)."""
    t = masks.mean(0)
    return unbiased_factor(masks.shape[0]) * (t * (1 - t)).clip(0)


def predicted_variance(method, samples):
    """samples: (N, ...) probabilities of one method -> its variance map."""
    if method in ALEATORIC_ONLY:
        return (samples * (1 - samples)).mean(0).clip(0)
    p = samples.mean(0)
    f = 1.0 if method in NO_CORRECTION else unbiased_factor(samples.shape[0])
    return f * (p * (1 - p)).clip(0)


def load_pred(pred_dir, case_name):
    path = os.path.join(pred_dir, f"{case_name}.npz")
    if not os.path.exists(path):
        return None
    return np.load(path)


def load_method_case(cfg, case_name, patient_id):
    """One case of a method -> {organ: (N, H, W, D) float32 probabilities}, or None."""
    npz = load_pred(cfg["pred_dir"], case_name)
    if npz is None:
        return None
    # Catch a case order that has shifted since the predictions were written.
    if patient_id is not None and "patient_id" in npz.files:
        stored = str(npz["patient_id"])
        if stored != patient_id:
            raise ValueError(f"{cfg['pred_dir']}/{case_name}.npz is patient {stored}, "
                             f"but the test loader has {patient_id} at this index")
    # An organ is missing when the method has no network for it.
    return {o: npz[f"{o}_samples"].astype(np.float32) for o in ORGANS if f"{o}_samples" in npz.files}


def case_patient_id(sample):
    """Patient id (folder name) from a dataset sample's image path:
    .../extendedPart/<patient_id>/MR_StorT2/image.nii[.gz]."""
    img = sample["image"]
    return os.path.basename(os.path.dirname(os.path.dirname(img)))
