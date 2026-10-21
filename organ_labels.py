"""
Label set-up shared by the training scripts, selected with --organ:

    multiclass  one network, 4-class softmax: 0 bg, 1 prostate WITHOUT the
                urethra, 2 rectum, 3 urethra (the original set-up)
    prostate    one binary network for the WHOLE prostate (urethra included)
    urethra     one binary network for the urethra
    rectum      one binary network for the rectum

A binary network is a 2-class softmax (0 = background, 1 = organ) trained with
the same cross-entropy as the multiclass one, which is equivalent to a sigmoid
with binary cross-entropy, so the model code needs no other change. The masks
come straight from the loader (target_class=organ), so the prostate is the
observers' whole prostate. With dataloader_crop the masks are voxel fractions;
binary networks are trained on them as soft targets (to_soft_target).
"""
import torch

ORGAN_CHOICES = ["multiclass", "prostate", "urethra", "rectum"]
MULTICLASS_IDS = {1: "prostate", 2: "rectum", 3: "urethra"}
ALL_ORGANS = ["prostate", "rectum", "urethra"]


def class_names(organ):
    """{class index: organ name} of the foreground classes."""
    return dict(MULTICLASS_IDS) if organ == "multiclass" else {1: organ}


def num_classes(organ):
    return 4 if organ == "multiclass" else 2


def loader_target(organ):
    """target_class for get_dataloaders: None returns all three masks."""
    return None if organ == "multiclass" else organ


def exp_tag(organ):
    """Suffix for run and checkpoint names; empty for the original set-up."""
    return "" if organ == "multiclass" else f"_{organ}"


def convert_multiclass(labels):
    """(B, 3, ...) [prostate, urethra, rectum] -> (B, 1, ...) long, 0 bg,
    1 prostate minus urethra, 2 rectum, 3 urethra. The loader's masks are
    voxel fractions; a voxel belongs to an organ when at least half of it does."""
    prostate = labels[:, 0:1] >= 0.5
    urethra = labels[:, 1:2] >= 0.5
    rectum = labels[:, 2:3] >= 0.5
    prostate = prostate & (~urethra)
    out = torch.zeros_like(labels[:, 0:1], dtype=torch.long)
    out[prostate] = 1
    out[rectum] = 2
    out[urethra] = 3
    return out


def to_class_index(labels, organ):
    """Loader label -> (B, 1, ...) long class indices for the chosen organ
    (a voxel is the organ when at least half of it is). Used for Dice."""
    if organ == "multiclass":
        return convert_multiclass(labels)
    return (labels[:, 0:1] >= 0.5).long()


def to_soft_target(labels, organ):
    """Loader label -> (B, C, ...) class probabilities, the cross-entropy target.

    Binary networks: [1 - f, f] with f the fraction of the voxel inside the
    annotator's contour, so boundary voxels are trained towards their partial
    volume instead of a hard 0/1 (cross-entropy accepts probability targets).
    Multiclass: one-hot of to_class_index (no soft version of the carved-out
    prostate)."""
    if organ == "multiclass":
        idx = convert_multiclass(labels)[:, 0]
        return torch.nn.functional.one_hot(idx, 4).movedim(-1, 1).float()
    f = labels[:, 0:1].float().clamp(0, 1)
    return torch.cat([1 - f, f], dim=1)
