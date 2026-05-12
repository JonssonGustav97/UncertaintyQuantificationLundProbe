import torch


def convert_labels(labels):
    """
    Convert multi-channel binary masks to a single integer label map.

    Input channel order from dataloaderV2: [prostate=ch0, urethra=ch1, rectum=ch2].
    Output class indices: 0=background, 1=prostate, 2=urethra, 3=rectum.
    Prostate mask excludes urethra voxels.
    """
    prostate = labels[:, 0:1] > 0
    urethra = labels[:, 1:2] > 0
    rectum = labels[:, 2:3] > 0

    prostate = prostate & (~urethra)

    labels_single = torch.zeros_like(labels[:, 0:1], dtype=torch.long)
    labels_single[prostate] = 1
    labels_single[urethra] = 2
    labels_single[rectum] = 3

    return labels_single
