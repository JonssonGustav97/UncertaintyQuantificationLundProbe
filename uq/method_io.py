"""Dataset location, organs, patient sets and helpers shared by prediction and the oracle."""

import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Dataset folder (with basePart/ and extendedPart/): $LUNDPROBE_ROOT, else data/lund-probe.
root_dir = os.environ.get("LUNDPROBE_ROOT", os.path.join(REPO_ROOT, "data", "lund-probe"))

ORGANS = ["prostate", "urethra"]

# The 35 patients with nine annotators: these five were used during development;
# the other 30 are the test set.
DEV_PATIENTS = ("newAcq_250d6075dd465a1a", "newAcq_433a8d44fddd5b7f", "newAcq_4a136e8fe320bd13",
                "newAcq_a2d24552f65c899e", "newAcq_e8b9b3930e9aa8f4")


def unbiased_factor(n):
    """n/(n-1); 1 for a single draw, which has no sample-variance estimate."""
    return n / (n - 1) if n > 1 else 1.0


def annotator_variance(masks):
    """masks: (n, ...) annotators' masks (voxel fractions) -> n/(n-1) t(1-t), t = their mean."""
    t = masks.mean(0)
    return unbiased_factor(masks.shape[0]) * (t * (1 - t)).clip(0)


def case_patient_id(sample):
    """Patient id (folder name) from a dataset sample's image path:
    .../extendedPart/<patient_id>/MR_StorT2/image.nii[.gz]."""
    img = sample["image"]
    return os.path.basename(os.path.dirname(os.path.dirname(img)))
