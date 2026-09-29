"""Same data, splits and augmentation as dataloaderV2, but a fixed physical
centre window instead of resizing the whole field of view.

dataloaderV2 resizes every volume to 256 x 256 x 64, so the voxel size depends
on the scan (the native grid is 1024 x 1024 x 88 at 0.438 or 0.469 mm in-plane,
2.5 mm slices). Here every volume is resampled to 1 x 1 x 2.5 mm and the central
256 x 256 x 64 voxels are taken, i.e. a 256 x 256 x 160 mm box in the middle of
the image regardless of where the prostate and urethra lie.

Only the native voxels covering that box are read from disk (~585 x 585 x 64
instead of 1024 x 1024 x 88) and then resampled, so the full volume is never
allocated.

The cache lives in its own directory — PersistentDataset hashes only the data
dict (the file paths), not the transforms, so sharing dataloaderV2's cache
would silently return its resized volumes.
"""

import os

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from monai.data import DataLoader, PersistentDataset
from monai.transforms import (
    Compose,
    ConcatItemsd,
    DeleteItemsd,
    EnsureTyped,
    RandAffined,
    RandFlipd,
    RandGaussianNoised,
    RandGaussianSmoothd,
    RandScaleIntensityd,
    RandShiftIntensityd,
    ScaleIntensityd,
    ToTensord,
)
from monai.transforms.transform import Transform

from dataloaderV2 import (
    AugmentedDataset, SelectOrganLabel, build_dataset_dicts, resolve_cache_root,
)

CROP_SIZE      = (256, 256, 64)    # output grid, voxels
TARGET_SPACING = (1.0, 1.0, 2.5)   # output voxel size, mm

MASK_KEYS = ["prostate", "urethra", "rectum"]


def center_crop_or_pad(arr, size=CROP_SIZE):
    """Centre-crop (or zero-pad) the last len(size) axes of arr to size.
    Uses the same centring as ResizeWithPadOrCropd, so images and the
    stacked test annotations line up voxel for voxel."""
    lead = arr.ndim - len(size)
    out  = arr
    for ax, target in enumerate(size, start=lead):
        n = out.shape[ax]
        if n > target:
            start = (n - target) // 2
            out   = np.take(out, np.arange(start, start + target), axis=ax)
        elif n < target:
            before = (target - n) // 2
            pad    = [(0, 0)] * out.ndim
            pad[ax] = (before, target - n - before)
            out    = np.pad(out, pad)
    return out


def load_center_crop(path, size=CROP_SIZE, spacing=TARGET_SPACING,
                     is_mask=False):
    """Read the central size * spacing mm box of a NIfTI file and resample it
    to `size` voxels of `spacing` mm.

    Slicing the nibabel proxy reads just the native voxels covering the box
    (1024 x 1024 x 88 as float32 is ~370 MB, more while decompressing — with
    several DataLoader workers, full reads run out of RAM). The box is then
    area-resampled (box filter when downsampling, so no aliasing). Masks are
    binarised before and thresholded at 0.5 after. Returns float32 (*size),
    zero-padded wherever the box extends past the volume.
    """
    img   = nib.load(path)
    shape = img.shape[:len(size)]
    zooms = img.header.get_zooms()[:len(size)]
    # native voxels spanning the target box along each axis
    window = tuple(max(1, int(round(t * sp / z)))
                   for t, sp, z in zip(size, spacing, zooms))
    slicer = tuple(
        slice((n - w) // 2, (n - w) // 2 + w) if n > w else slice(None)
        for n, w in zip(shape, window)
    )
    arr = np.asarray(img.dataobj[slicer], dtype=np.float32)
    if is_mask:
        arr = (arr > 0).astype(np.float32)
    arr = center_crop_or_pad(arr, window)   # only pads, if anything

    if window != tuple(size):
        t   = torch.from_numpy(arr)[None, None]
        arr = F.interpolate(t, size=tuple(size), mode="area")[0, 0].numpy()
        if is_mask:
            arr = (arr >= 0.5).astype(np.float32)
    return arr


class LoadCenterCropd(Transform):
    """LoadImaged + EnsureChannelFirstd + resample + centre crop in one step,
    reading only the needed window: {key: path} -> {key: (1, *size) float32}.
    Every key except "image" is treated as a mask."""

    def __init__(self, keys, size=CROP_SIZE, spacing=TARGET_SPACING):
        self.keys    = keys
        self.size    = size
        self.spacing = spacing

    def __call__(self, data):
        data = dict(data)
        for key in self.keys:
            data[key] = load_center_crop(
                data[key], self.size, self.spacing, is_mask=(key != "image"),
            )[np.newaxis]
        return data


class StackCroppedAnnotations(Transform):
    """Load every observer mask of a key, resample + crop it straight away
    (a full 1024 x 1024 x 88 float mask is ~370 MB) and stack them:
    (N_observers, 1, *CROP_SIZE)."""

    def __init__(self, keys, size=CROP_SIZE, spacing=TARGET_SPACING):
        self.keys    = keys
        self.size    = size
        self.spacing = spacing

    def __call__(self, data):
        for key in self.keys:
            paths = data[key]
            if isinstance(paths, list):
                masks = []
                for p in paths:
                    masks.append(load_center_crop(
                        p, self.size, self.spacing, is_mask=True,
                    )[np.newaxis])
                data[key] = np.stack(masks, axis=0)
        return data


def get_dataloaders(
        root_dir,
        batch_size=2,
        num_workers=0,
        dataset_type="basePart",
        min_annotations=1,
        target_class="prostate",   # "prostate" | "urethra" | "rectum" | None
        annotator=None,            # if set, keep only this annotator's masks
        crop_size=CROP_SIZE,
        spacing=TARGET_SPACING,
        cache_root=None,           # see dataloaderV2.resolve_cache_root
):
    assert target_class in ("prostate", "urethra", "rectum", None)

    all_data = build_dataset_dicts(
        root_dir, dataset_type=dataset_type, min_annotations=min_annotations,
        annotator=annotator,
    )

    cache_root = resolve_cache_root(cache_root)
    # Spacing is part of the name: the older "crop_256x256x88*" caches hold
    # native-resolution crops and must not be mixed in.
    cache_dir = os.path.join(
        cache_root,
        "crop_" + "x".join(map(str, crop_size))
        + "_" + "x".join(f"{s:g}" for s in spacing) + "mm",
    )
    os.makedirs(cache_dir, exist_ok=True)

    if dataset_type == "basePart":
        train_data = all_data["train"]
        val_data   = all_data["val"]

        keys = ["image"] + MASK_KEYS
        # Intensity is min-max scaled over the cropped window (the full volume
        # is never loaded), not over the whole field of view as in dataloaderV2.
        base_transforms = Compose([
            LoadCenterCropd(keys=keys, size=crop_size, spacing=spacing),
            ScaleIntensityd(keys=["image"]),
            EnsureTyped(keys=keys),
        ])

        if target_class is None:
            # The per-organ keys are dropped once merged into "label" so
            # batches don't carry every mask twice.
            label_setup      = [ConcatItemsd(keys=MASK_KEYS, name="label", dim=0),
                                DeleteItemsd(keys=MASK_KEYS)]
            val_label_setup  = [ConcatItemsd(keys=MASK_KEYS, name="label", dim=0),
                                DeleteItemsd(keys=MASK_KEYS)]
            aug_spatial_keys = keys
        else:
            label_setup      = [SelectOrganLabel(target_class)]
            val_label_setup  = [SelectOrganLabel(target_class)]
            aug_spatial_keys = ["image", target_class]

        aug_transforms = Compose([
            RandFlipd(keys=aug_spatial_keys, prob=0.5, spatial_axis=0),
            RandAffined(
                keys=aug_spatial_keys,
                mode=["bilinear"] + ["nearest"] * (len(aug_spatial_keys) - 1),
                prob=0.7,
                rotate_range=(np.pi / 18, np.pi / 18, np.pi / 18),
                padding_mode="border",
            ),
            RandGaussianNoised(keys=["image"], prob=0.3, mean=0.0, std=0.05),
            RandGaussianSmoothd(
                keys=["image"], prob=0.2,
                sigma_x=(0.5, 1.5), sigma_y=(0.5, 1.5), sigma_z=(0.25, 0.75),
            ),
            RandScaleIntensityd(keys=["image"], factors=0.15, prob=0.3),
            RandShiftIntensityd(keys=["image"], offsets=0.10, prob=0.3),
        ] + label_setup + [
            ToTensord(keys=["image", "label"]),
        ])

        val_post_transforms = Compose(
            val_label_setup + [ToTensord(keys=["image", "label"])]
        )

        train_persistent = PersistentDataset(
            data=train_data, transform=base_transforms,
            cache_dir=os.path.join(cache_dir, "train"),
        )
        val_persistent = PersistentDataset(
            data=val_data, transform=base_transforms,
            cache_dir=os.path.join(cache_dir, "val"),
        )

        train_ds = AugmentedDataset(train_persistent, aug_transforms)
        val_ds   = AugmentedDataset(val_persistent,   val_post_transforms)

        # No pin_memory: with 8 workers each prefetching batch-8 3D volumes,
        # page-locking them failed with "CUDA error: out of memory" on Windows.
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=False, persistent_workers=False,
        )
        val_loader = DataLoader(
            val_ds, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=False, persistent_workers=False,
        )
        return train_loader, val_loader

    # -----------------------------------------------------------------------
    # extendedPart (test) — all masks kept as stacked annotations
    # -----------------------------------------------------------------------
    # Same geometry and window-wise intensity scaling as train/val.
    test_transforms = Compose([
        LoadCenterCropd(keys=["image"], size=crop_size, spacing=spacing),
        StackCroppedAnnotations(keys=MASK_KEYS, size=crop_size, spacing=spacing),
        ScaleIntensityd(keys=["image"]),
        ToTensord(keys=["image"] + MASK_KEYS),
    ])

    test_ds = PersistentDataset(
        data=all_data["test"], transform=test_transforms,
        cache_dir=os.path.join(cache_dir, "test"),
    )
    return DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
