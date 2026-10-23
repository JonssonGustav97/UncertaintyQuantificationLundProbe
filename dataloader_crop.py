"""Data loading for every method: LUND-PROBE basePart (train / validation,
80 / 20 split by patient) and extendedPart (test).

The native grid is 1024 x 1024 x 88 at 0.438 or 0.469 mm in-plane, 2.5 mm
slices. Every volume is resampled to 1 x 1 x 2.5 mm and the central
256 x 256 x 64 voxels are taken, i.e. a 256 x 256 x 160 mm box in the middle of
the image regardless of where the prostate and urethra lie.

Only the native voxels covering that box are read from disk (~585 x 585 x 64
instead of 1024 x 1024 x 88) and then resampled, so the full volume is never
allocated.

Resampling is exact area averaging, and the masks keep their partial-volume
fractions (fraction of the 1 mm voxel inside the contour) instead of being
thresholded, for training targets and test annotations alike. Augmentation is
in-plane (flip, rotation +-15 deg, scale +-10 %) with bilinear mask resampling.
This follows DrDryg/lundprobe-uncertainty (docs/data.md).

PersistentDataset caches the preprocessed volumes, keyed on the data dicts (the
file paths) only, so every preprocessing has its own cache folder (crop_cache_dir).
"""

import os

import nibabel as nib
import numpy as np
import torch
from monai.data import DataLoader, PersistentDataset
from monai.transforms import (
    Compose,
    EnsureTyped,
    RandAffined,
    RandFlipd,
    RandGaussianNoised,
    RandGaussianSmoothd,
    RandScaleIntensityd,
    RandShiftIntensityd,
    ToTensord,
)
from monai.transforms.transform import Transform
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

CROP_SIZE      = (256, 256, 64)    # output grid, voxels
TARGET_SPACING = (1.0, 1.0, 2.5)   # output voxel size, mm

# Every mask the data dicts hold (and the cache stores); the networks use
# prostate and urethra.
MASK_KEYS = ["prostate", "urethra", "rectum"]


def find_file_with_extensions(folder, basename, exts=(".nii", ".nii.gz")):
    for ext in exts:
        path = os.path.join(folder, f"{basename}{ext}")
        if os.path.exists(path):
            return path
    return None


class AugmentedDataset(Dataset):
    """
    Wraps a PersistentDataset and applies randomised augmentation at
    read time. Nothing augmented is ever written to disk.
    """
    def __init__(self, persistent_ds, augment_transform):
        self.ds  = persistent_ds
        self.aug = augment_transform

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        return self.aug(self.ds[idx])


def build_dataset_dicts(
        root_dir,
        val_ratio=0.2,
        seed=42,
        dataset_type="basePart",
        min_annotations=1,
        annotator=None,
):
    root_dir = os.path.join(root_dir, dataset_type)
    patients = sorted(os.listdir(root_dir))
    patients = [p for p in patients if os.path.isdir(os.path.join(root_dir, p))]

    if dataset_type == "basePart":
        train_patients, val_patients = train_test_split(
            patients, test_size=val_ratio, random_state=seed
        )
        dataset_splits = {"train": train_patients, "val": val_patients}
    else:
        dataset_splits = {"test": patients}

    def collect_samples(patient_list):
        data = []
        for patient in patient_list:
            mr_folder      = os.path.join(root_dir, patient, "MR_StorT2")
            observer_folder = os.path.join(mr_folder, "observerData")

            image_path = find_file_with_extensions(mr_folder, "image")
            if image_path is None:
                print(f"[Skip] No image for {patient}")
                continue

            files          = os.listdir(mr_folder)
            prostate_masks = [f for f in files if f.lower().startswith("mask_prostate_")]
            urethra_masks  = [f for f in files if f.lower().startswith("mask_urethra_")]

            if annotator is not None:
                prostate_masks = [f for f in prostate_masks if f.lower() in (
                    f"mask_prostate_{annotator}.nii.gz",
                    f"mask_prostate_{annotator}.nii")]
                urethra_masks  = [f for f in urethra_masks if f.lower() in (
                    f"mask_urethra_{annotator}.nii.gz",
                    f"mask_urethra_{annotator}.nii")]

            if len(prostate_masks) < min_annotations:
                if annotator is None:   # only noisy when not filtering by annotator
                    print(f"[Skip] {patient} prostate < {min_annotations}")
                continue

            if dataset_type == "extendedPart":
                rectum_masks = []
                if os.path.exists(observer_folder):
                    rectum_masks = [
                        f for f in os.listdir(observer_folder)
                        if f.lower().startswith("mask_rectum_step2_obs")
                    ]
                    if len(rectum_masks) < min_annotations:
                        print(f"[Skip] {patient} rectum < {min_annotations}")
                        continue

                data.append({
                    "image":    image_path,
                    "prostate": [os.path.join(mr_folder, f) for f in prostate_masks],
                    "urethra":  [os.path.join(mr_folder, f) for f in urethra_masks],
                    "rectum":   [os.path.join(observer_folder, f) for f in rectum_masks],
                })

            else:
                rectum_path = find_file_with_extensions(mr_folder, "mask_Rectum")
                if rectum_path is None:
                    print(f"[Skip] No rectum mask for {patient}")
                    continue

                for prostate_mask in prostate_masks:
                    name = (prostate_mask.lower()
                            .replace("mask_prostate_", "")
                            .replace(".nii.gz", "")
                            .replace(".nii", ""))

                    urethra_match = [f for f in urethra_masks if name in f.lower()]
                    if not urethra_match:
                        continue

                    data.append({
                        "image":    image_path,
                        "prostate": os.path.join(mr_folder, prostate_mask),
                        "urethra":  os.path.join(mr_folder, urethra_match[0]),
                        "rectum":   rectum_path,
                    })

        return data

    all_data = {k: collect_samples(v) for k, v in dataset_splits.items()}
    for k, v in all_data.items():
        print(f"[Info] {k} samples: {len(v)}")
    return all_data


DEFAULT_CACHE_ROOT = os.path.join(r"C:\Users\Gustav\PycharmProjects\PythonProject", "monai_cache")


def resolve_cache_root(cache_root=None):
    """Cache location: the argument, else $LUNDPROBE_CACHE, else the local default."""
    return cache_root or os.environ.get("LUNDPROBE_CACHE") or DEFAULT_CACHE_ROOT


class SelectOrganSoftLabel(Transform):
    """label = the organ's mask as it is: the fraction of each voxel inside the
    annotator's contour."""

    def __init__(self, target_class):
        assert target_class in ("prostate", "urethra")
        self.target_class = target_class

    def __call__(self, data):
        data["label"] = torch.as_tensor(data[self.target_class]).float().clamp(0, 1)
        for key in MASK_KEYS:
            data.pop(key, None)
        return data


def area_weights(n_in, z_in, n_out, z_out):
    """Exact area (overlap) weights of one axis: (n_out, n_in) matrix whose row
    j averages the native voxels by how much of output voxel j they cover. The
    n_out * z_out mm box is centred on the volume; parts of it outside the
    volume get no weight, i.e. zero padding. Also returns the native index
    range [i0, i1) the box touches, so only that part is read."""
    length = n_out * z_out
    start = (n_in * z_in - length) / 2                      # box start, mm
    i0 = max(int(np.floor(start / z_in)), 0)
    i1 = min(int(np.ceil((start + length) / z_in)), n_in)
    src_lo = np.arange(i0, i1) * z_in                       # native voxel edges, mm
    out_lo = start + np.arange(n_out) * z_out               # output voxel edges, mm
    overlap = (np.minimum(out_lo[:, None] + z_out, src_lo[None, :] + z_in)
               - np.maximum(out_lo[:, None], src_lo[None, :]))
    return np.clip(overlap, 0, None) / z_out, i0, i1


def load_center_crop(path, size=CROP_SIZE, spacing=TARGET_SPACING,
                     is_mask=False):
    """Read the central size * spacing mm box of a NIfTI file and resample it
    to `size` voxels of `spacing` mm by exact area averaging: every output
    voxel is the overlap-weighted mean of the native voxels it covers.

    Slicing the nibabel proxy reads just the native voxels covering the box
    (1024 x 1024 x 88 as float32 is ~370 MB, more while decompressing — with
    several DataLoader workers, full reads run out of RAM). Masks (native 0/1)
    are NOT thresholded afterwards: a mask voxel holds the fraction of it that
    lies inside the contour, as in DrDryg/lundprobe-uncertainty. Returns
    float32 (*size), zero-padded wherever the box extends past the volume.
    """
    img   = nib.load(path)
    shape = img.shape[:len(size)]
    zooms = img.header.get_zooms()[:len(size)]
    axes  = [area_weights(n, float(z), t, sp) for n, z, t, sp in zip(shape, zooms, size, spacing)]
    arr = np.asarray(img.dataobj[tuple(slice(i0, i1) for _, i0, i1 in axes)], dtype=np.float32)
    if is_mask:
        arr = (arr > 0).astype(np.float32)
    for ax, (w, _, _) in enumerate(axes):
        # contract this axis with its weights; tensordot puts the new axis
        # last, so move it back into place
        arr = np.moveaxis(np.tensordot(arr, w.astype(np.float32), axes=([ax], [1])), -1, ax)
    if is_mask:
        arr = np.clip(arr, 0.0, 1.0)
    return np.ascontiguousarray(arr, dtype=np.float32)


def body_mask_path(image_path):
    """.../<patient>/MR_StorT2/image.nii(.gz) -> .../<patient>/sCT/mask_BODY.nii.gz"""
    return os.path.join(os.path.dirname(os.path.dirname(image_path)), "sCT", "mask_BODY.nii.gz")


def load_t2_center_crop(path, size=CROP_SIZE, spacing=TARGET_SPACING):
    """The T2 crop normalised as in DrDryg/lundprobe-uncertainty (add_t2.py +
    transforms.t2_median): set to 0 outside the body outline (sCT/mask_BODY),
    divided by the patient's median T2 intensity inside the body over the kept
    slices (the same 64 central slices as the crop), then area-resampled like
    load_center_crop. Tissue ends up ~1, outside the body 0; the median differs
    ~3x between the old and new acquisitions, so a fixed scale would not do.

    The body mask lies on a sub-box of the T2 grid with the same voxel size
    (a pure index offset, read from the affines)."""
    img   = nib.load(path)
    shape = img.shape[:3]
    zooms = img.header.get_zooms()[:3]
    axes  = [area_weights(n, float(z), t, sp) for n, z, t, sp in zip(shape, zooms, size, spacing)]
    body_img = nib.load(body_mask_path(path))
    if not np.allclose(body_img.affine[:3, :3], img.affine[:3, :3], atol=1e-3):
        raise ValueError(f"{body_mask_path(path)}: not on the T2 voxel grid")
    # T2 index of body voxel (0, 0, 0)
    off = np.rint(np.linalg.solve(img.affine, body_img.affine @ [0, 0, 0, 1])[:3]).astype(int)

    # One read covering the crop window and the body (in-plane), kept slices only.
    region = []
    for a in range(3):
        _, c0, c1 = axes[a]
        if a < 2:
            b0, b1 = max(off[a], 0), min(off[a] + body_img.shape[a], shape[a])
            region.append((min(c0, b0), max(c1, b1)))
        else:
            region.append((c0, c1))
    raw = np.asarray(img.dataobj[tuple(slice(lo, hi) for lo, hi in region)])

    body = np.zeros(raw.shape, bool)
    src, dst = [], []
    for (lo, hi), o, n in zip(region, off, body_img.shape[:3]):
        s0, s1 = max(lo - o, 0), min(hi - o, n)
        src.append(slice(s0, s1)); dst.append(slice(s0 + o - lo, s1 + o - lo))
    if all(s.stop > s.start for s in src):
        body[tuple(dst)] = np.asarray(body_img.dataobj[tuple(src)]) > 0
    if not body.any():
        raise ValueError(f"{path}: empty body mask over the kept slices")
    median = float(np.median(raw[body]))

    win = tuple(slice(axes[a][1] - region[a][0], axes[a][2] - region[a][0]) for a in range(3))
    arr = np.where(body[win], raw[win].astype(np.float32), 0.0).astype(np.float32) / median
    for ax, (w, _, _) in enumerate(axes):
        arr = np.moveaxis(np.tensordot(arr, w.astype(np.float32), axes=([ax], [1])), -1, ax)
    return np.ascontiguousarray(arr, dtype=np.float32)


class LoadCenterCropd(Transform):
    """LoadImaged + EnsureChannelFirstd + resample + centre crop in one step,
    reading only the needed window: {key: path} -> {key: (1, *size) float32}.
    "image" is the T2, normalised by load_t2_center_crop; every other key is
    treated as a mask."""

    def __init__(self, keys, size=CROP_SIZE, spacing=TARGET_SPACING):
        self.keys    = keys
        self.size    = size
        self.spacing = spacing

    def __call__(self, data):
        data = dict(data)
        for key in self.keys:
            if key == "image":
                data[key] = load_t2_center_crop(data[key], self.size, self.spacing)[np.newaxis]
            else:
                data[key] = load_center_crop(
                    data[key], self.size, self.spacing, is_mask=True,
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
        target_class="prostate",   # "prostate" | "urethra"
        annotator=None,            # if set, keep only this annotator's masks
        crop_size=CROP_SIZE,
        spacing=TARGET_SPACING,
        cache_root=None,           # see resolve_cache_root
):
    """basePart: (train_loader, val_loader), one item per (patient, annotator)
    with "image" and "label" (the target_class mask). extendedPart: the test
    loader, one item per patient with every annotator's mask of each organ,
    stacked as (N_observers, 1, *crop_size)."""
    all_data = build_dataset_dicts(
        root_dir, dataset_type=dataset_type, min_annotations=min_annotations,
        annotator=annotator,
    )

    cache_dir = crop_cache_dir(cache_root, crop_size, spacing)

    if dataset_type == "basePart":
        train_data = all_data["train"]
        val_data   = all_data["val"]

        keys = ["image"] + MASK_KEYS
        # Image: T2 / median body intensity, 0 outside the body (load_t2_center_crop).
        base_transforms = Compose([
            LoadCenterCropd(keys=keys, size=crop_size, spacing=spacing),
            EnsureTyped(keys=keys),
        ])

        label_setup      = [SelectOrganSoftLabel(target_class)]
        aug_spatial_keys = ["image", target_class]

        aug_transforms = Compose([
            RandFlipd(keys=aug_spatial_keys, prob=0.5, spatial_axis=0),
            # In-plane only (the third angle turns the axial plane; out-of-plane
            # rotations would mix the 2.5 mm slices): rotation +-15 deg and
            # scale +-10 %. Masks are resampled bilinearly so they stay
            # fractions; the image keeps border padding.
            RandAffined(
                keys=aug_spatial_keys,
                mode=["bilinear"] * len(aug_spatial_keys),
                prob=0.7,
                rotate_range=(0.0, 0.0, np.pi / 12),
                scale_range=(0.1, 0.1, 0.0),
                padding_mode=["border"] + ["zeros"] * (len(aug_spatial_keys) - 1),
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
            label_setup + [ToTensord(keys=["image", "label"])]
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

    # extendedPart (test): every annotator's masks, same geometry and intensity
    # normalisation as train/val.
    test_transforms = Compose([
        LoadCenterCropd(keys=["image"], size=crop_size, spacing=spacing),
        StackCroppedAnnotations(keys=MASK_KEYS, size=crop_size, spacing=spacing),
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


def crop_cache_dir(cache_root=None, crop_size=CROP_SIZE, spacing=TARGET_SPACING):
    """Cache folder of this geometry and preprocessing. PersistentDataset keys
    its cache on the data dicts (file paths) only, not on the transforms, so
    every preprocessing needs its own folder:
      _frac    exact area resampling, masks kept as voxel fractions
      _t2med   T2 / median body intensity, 0 outside the body"""
    cache_dir = os.path.join(
        resolve_cache_root(cache_root),
        "crop_" + "x".join(map(str, crop_size))
        + "_" + "x".join(f"{s:g}" for s in spacing) + "mm_frac_t2med",
    )
    os.makedirs(cache_dir, exist_ok=True)
    return cache_dir


def get_val_patient_loader(root_dir, organs=("prostate", "urethra"), crop_size=CROP_SIZE,
                           spacing=TARGET_SPACING, cache_root=None, num_workers=0, annotator=None):
    """The validation split (basePart, same split as get_dataloaders) one
    PATIENT per item, with every annotator's mask of each organ:
    {"image": (1, 1, H, W, D), organ: (1, N_annotators, 1, H, W, D)}. The
    target of the validation is their mean (the rater mean), scored on the
    whole volume without augmentation. With `annotator`, only the patients that
    annotator delineated and only their mask."""
    val_entries = build_dataset_dicts(root_dir, dataset_type="basePart", annotator=annotator)["val"]
    patients = {}
    for e in val_entries:                    # one entry per (patient, annotator)
        p = patients.setdefault(e["image"], {"image": e["image"], **{o: [] for o in organs}})
        for o in organs:
            p[o].append(e[o])
    data = list(patients.values())
    transforms = Compose([
        LoadCenterCropd(keys=["image"], size=crop_size, spacing=spacing),
        StackCroppedAnnotations(keys=list(organs), size=crop_size, spacing=spacing),
        ToTensord(keys=["image", *organs]),
    ])
    ds = PersistentDataset(data=data, transform=transforms,
                           cache_dir=os.path.join(crop_cache_dir(cache_root, crop_size, spacing),
                                                  "val_patients"))
    return DataLoader(ds, batch_size=1, shuffle=False, num_workers=num_workers, pin_memory=False)
