"""Shared method config and prediction loading.

Both evaluate_all.py (full metric sweep) and dvh_analysis.py (DVH only) read
predictions through here, so method config lives in exactly one place.

Paths are resolved against this file's location, not the working directory, so
the scripts behave the same whether run from the repo root or from scripts/.
"""

import glob
import os

import numpy as np
import torch

SCRIPTS_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPTS_DIR)

root_dir = r"F:\dataset\LundProbe\lund-probe"

diffusion_root    = r"F:\lundprobe_diffusion_test"
diffusion_sampler = "ddpm"          # "ddpm" or "ddim"
diffusion_version = "version_3"

# The rectum is no longer evaluated: the per-organ (binary) networks do not
# predict it. Multiclass predictions still store rectum_samples.
ORGANS = ["prostate", "urethra"]


def _pred_dir(name):
    return os.path.join(SCRIPTS_DIR, "predictions", name)


# Where each method's predictions are: those of the chosen models (trained on
# Arrhenius / Flow-SSN locally; results_arrhenius/run_pipeline.sh), so a plain
# evaluate_all.py run evaluates every method together and the figures hold them
# all. The U-Net family at Dice loss weight 0; PHiSeg = zdim 6, beta 2.
_RESULTS = os.path.join(SCRIPTS_DIR, "results_arrhenius")
DEFAULT_PRED_DIRS = {
    **{m: os.path.join(_RESULTS, "unet_dice", "dice0", "predictions", m)
       for m in ("baseline", "mcd", "tta", "condunet")},
    "ensemble": os.path.join(SCRIPTS_DIR, "predictionsV2", "ensemble"),
    "probunet": os.path.join(_RESULTS, "probabilistic", "predictions", "probunet"),
    "phiseg":   os.path.join(_RESULTS, "probabilistic", "predictions", "phiseg_z6_b2"),
    "flowssn":  os.path.join(_RESULTS, "probabilistic", "predictions", "flowssn"),
}
# $PREDICTIONS_ROOT instead points every method at <root>/<method> (e.g. an
# experiment written with predict_v2.py --out_dir, such as one Dice weight).
PREDICTIONS_ROOT = os.environ.get("PREDICTIONS_ROOT")


def _pred_dir_v2(name):
    return os.path.join(PREDICTIONS_ROOT, name) if PREDICTIONS_ROOT else DEFAULT_PRED_DIRS[name]


# Crop-geometry predictions from predict_v2.py (1 x 1 x 2.5 mm, central
# 256 x 256 x 64); evaluate against dataloader_crop's test set.
# Diffusion is left out for now: its samples are in the resize geometry
# (dataloaderV2), so they cannot be compared voxel for voxel with these.
# Its entry, for when crop-geometry diffusion samples exist:
#     "diffusion": {"type": "diffusion", "title_prefix": "Diffusion "},
METHODS = {
    "baseline":  {"pred_dir": _pred_dir_v2("baseline"), "title_prefix": "Baseline "},
    "mcd":       {"pred_dir": _pred_dir_v2("mcd"),      "title_prefix": "MCD "},
    "ensemble":  {"pred_dir": _pred_dir_v2("ensemble"), "title_prefix": "Ensemble "},
    "tta":       {"pred_dir": _pred_dir_v2("tta"),      "title_prefix": "TTA "},
    "condunet":  {"pred_dir": _pred_dir_v2("condunet"), "title_prefix": "Cond. ensemble "},
    "probunet":  {"pred_dir": _pred_dir_v2("probunet"), "title_prefix": "ProbUNet "},
    "phiseg":    {"pred_dir": _pred_dir_v2("phiseg"),   "title_prefix": "PHiSeg "},
    "flowssn":   {"pred_dir": _pred_dir_v2("flowssn"),  "title_prefix": "Flow-SSN "},
}


def load_pred(pred_dir, case_name):
    path = os.path.join(pred_dir, f"{case_name}.npz")
    if not os.path.exists(path):
        return None
    return np.load(path)


def _resolve_diffusion_dir(organ, sampler):
    """Find the run dir for an organ/sampler, e.g.
    '..._SD_prostate_eval_test_ddpm' (timestamp prefix ignored)."""
    pattern = os.path.join(diffusion_root, f"*_SD_{organ}_eval_test_{sampler}")
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(
            f"No diffusion run dir for organ={organ} sampler={sampler} "
            f"under {diffusion_root} (pattern {os.path.basename(pattern)})"
        )
    return matches[0]


def load_diffusion_case(patient_id, sampler=diffusion_sampler):
    """One patient's diffusion samples for every organ, matched by patient_id.

    Stored per organ as logits of shape (D, N, H, W, 1); converted to
    probabilities via sigmoid and reordered to (N, H, W, D) so they match the
    (N, H, W, D) probability samples the npz methods produce.
    Returns {organ: (N, H, W, D)} or None if any organ file is missing.
    """
    organ_samples = {}
    for organ in ORGANS:
        run_dir = _resolve_diffusion_dir(organ, sampler)
        fpath = os.path.join(
            run_dir, "testtube", diffusion_version,
            f"lundprobe_test_sampling_{sampler}_patientid_{patient_id}.npy",
        )
        if not os.path.exists(fpath):
            print(f"[diffusion] missing {organ} file for {patient_id}: {fpath}")
            return None
        payload = np.load(fpath, allow_pickle=True).item()
        logits  = torch.as_tensor(payload["generated_samples"]).float().cpu()
        probs   = torch.sigmoid(logits)[..., 0]     # (D, N, H, W)
        probs   = probs.permute(1, 2, 3, 0)         # (N, H, W, D)
        organ_samples[organ] = probs.numpy()

    # The prostate is evaluated whole (urethra included), so it is used as is.
    return organ_samples


def load_method_case(cfg, case_name, patient_id):
    """Unified per-case loader → {organ: (N, H, W, D) probs} or None.

    npz methods are keyed by case_name; diffusion is keyed by patient_id.
    """
    if cfg.get("type") == "diffusion":
        return load_diffusion_case(patient_id)
    npz = load_pred(cfg["pred_dir"], case_name)
    if npz is None:
        return None
    # predict_v2.py stores the patient id; catch a case order that has shifted.
    if patient_id is not None and "patient_id" in npz.files:
        stored = str(npz["patient_id"])
        if stored != patient_id:
            raise ValueError(f"{cfg['pred_dir']}/{case_name}.npz is patient {stored}, "
                             f"but the test loader has {patient_id} at this index")
    # predict_v2.py stores float16 by default; compute in float32 regardless.
    # The prostate is the whole prostate: files written before the switch kept
    # prostate-minus-urethra in prostate_samples and the whole prostate in
    # prostate_whole_samples.
    keys = {o: f"{o}_samples" for o in ORGANS}
    if "prostate_whole_samples" in npz.files:
        keys["prostate"] = "prostate_whole_samples"
    # An organ is missing when the method has no network for it (yet).
    return {o: npz[k].astype(np.float32) for o, k in keys.items() if k in npz.files}


def case_patient_id(sample):
    """Patient id (folder name) from a dataset sample's image path:
    .../extendedPart/<patient_id>/MR_StorT2/image.nii[.gz]."""
    img = sample["image"]
    return os.path.basename(os.path.dirname(os.path.dirname(img)))
