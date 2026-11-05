"""
Label set-up shared by the training scripts: one binary network per organ,
selected with --organ (prostate = the whole prostate, urethra included).

A binary network is a 2-class softmax (0 = background, 1 = organ) trained with
cross-entropy, which is equivalent to a sigmoid with binary cross-entropy. The
loader's masks are voxel fractions (the fraction of each voxel inside the
annotator's contour) and are used as soft targets (to_soft_target).
"""
import torch

ORGAN_CHOICES = ["prostate", "urethra"]
NUM_CLASSES = 2


def exp_tag(organ):
    """Suffix for run and checkpoint names."""
    return f"_{organ}"


def to_class_index(labels):
    """Loader label (B, 1, ...) -> (B, 1, ...) long, 1 where at least half of the
    voxel is the organ. Used for Dice."""
    return (labels[:, 0:1] >= 0.5).long()


def to_soft_target(labels):
    """Loader label (B, 1, ...) -> (B, 2, ...) class probabilities [1 - f, f], the
    cross-entropy target, with f the fraction of the voxel inside the contour."""
    f = labels[:, 0:1].float().clamp(0, 1)
    return torch.cat([1 - f, f], dim=1)
