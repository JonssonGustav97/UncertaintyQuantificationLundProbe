"""Whole-volume loader: every scan resized to 256 x 256 x 64 voxels (the voxel
size follows the scan; dataloader_crop instead crops a fixed 1 x 1 x 2.5 mm box).

Preprocessing as in dataloader_crop / DrDryg/lundprobe-uncertainty (docs/data.md):
resampling is exact area averaging, and the masks keep their partial-volume
fractions (fraction of each output voxel inside the contour) instead of being
thresholded, for training targets and test annotations alike. The T2 is set to
0 outside the body outline and divided by its median inside the body.
Augmentation is in-plane (flip, rotation +-15 deg, scale +-10 %) with bilinear
mask resampling.
"""

import os
import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from monai.transforms import (
    Compose,
    ConcatItemsd,
    ToTensord,
    RandFlipd,
    RandAffined,
    RandGaussianNoised,
    RandGaussianSmoothd,
    RandScaleIntensityd,
    RandShiftIntensityd,
    EnsureTyped,
)
from monai.data import DataLoader
from monai.transforms.transform import Transform
from monai.data import PersistentDataset

RESIZE_SIZE = (256, 256, 64)   # output grid, voxels
MASK_KEYS   = ["prostate", "urethra", "rectum"]

def find_file_with_extensions(folder, basename, exts=(".nii", ".nii.gz")):
    for ext in exts:
        path = os.path.join(folder, f"{basename}{ext}")
        if os.path.exists(path):
            return path
    return None

class SelectOrganLabel(Transform):

    def __init__(self, target_class: str):
        assert target_class in ("prostate", "urethra", "rectum", None)
        self.target_class = target_class

    def __call__(self, data):
        data["label"] = (data[self.target_class] > 0.5).float()
        for key in ("prostate", "urethra", "rectum"):
            data.pop(key, None)
        return data

def resample_whole(arr, size=RESIZE_SIZE):
    """Exact area resampling of the whole volume to `size` voxels: every output
    voxel is the overlap-weighted mean of the native voxels it covers (the
    weights of dataloader_crop.area_weights, with the box spanning the volume)."""
    from dataloader_crop import area_weights   # here: dataloader_crop imports this module
    arr = np.asarray(arr, dtype=np.float32)
    for ax, n_out in enumerate(size):
        n_in = arr.shape[ax]
        w, _, _ = area_weights(n_in, 1.0, n_out, n_in / n_out)
        # contract this axis with its weights; tensordot puts the new axis last
        arr = np.moveaxis(np.tensordot(arr, w.astype(np.float32), axes=([ax], [1])), -1, ax)
    return np.ascontiguousarray(arr, dtype=np.float32)


def load_mask_resized(path, size=RESIZE_SIZE):
    """A mask resampled to `size`, NOT thresholded afterwards: each voxel holds
    the fraction of it inside the contour."""
    arr = (np.asarray(nib.load(path).dataobj) > 0).astype(np.float32)
    return np.clip(resample_whole(arr, size), 0.0, 1.0)


def load_t2_resized(path, size=RESIZE_SIZE):
    """The T2 normalised as in dataloader_crop.load_t2_center_crop - 0 outside the
    body outline (sCT/mask_BODY), divided by the median T2 intensity inside the
    body (here over all slices, which this loader keeps) - then resampled to `size`.

    The body mask lies on a sub-box of the T2 grid with the same voxel size
    (a pure index offset, read from the affines)."""
    from dataloader_crop import body_mask_path
    img = nib.load(path)
    raw = np.asarray(img.dataobj, dtype=np.float32)
    body_img = nib.load(body_mask_path(path))
    if not np.allclose(body_img.affine[:3, :3], img.affine[:3, :3], atol=1e-3):
        raise ValueError(f"{body_mask_path(path)}: not on the T2 voxel grid")
    # T2 index of body voxel (0, 0, 0)
    off = np.rint(np.linalg.solve(img.affine, body_img.affine @ [0, 0, 0, 1])[:3]).astype(int)

    body = np.zeros(raw.shape[:3], bool)
    src, dst = [], []
    for o, n_body, n_t2 in zip(off, body_img.shape[:3], raw.shape[:3]):
        s0, s1 = max(-o, 0), min(n_t2 - o, n_body)
        src.append(slice(s0, s1)); dst.append(slice(s0 + o, s1 + o))
    if all(s.stop > s.start for s in src):
        body[tuple(dst)] = np.asarray(body_img.dataobj[tuple(src)]) > 0
    if not body.any():
        raise ValueError(f"{path}: empty body mask")
    median = float(np.median(raw[body]))
    return resample_whole(np.where(body, raw, 0.0).astype(np.float32) / median, size)


class LoadResizedd(Transform):
    """{key: path} -> {key: (1, *size) float32}. "image" is the T2, normalised by
    load_t2_resized; every other key is a mask (load_mask_resized)."""

    def __init__(self, keys, size=RESIZE_SIZE):
        self.keys = keys
        self.size = size

    def __call__(self, data):
        data = dict(data)
        for key in self.keys:
            load = load_t2_resized if key == "image" else load_mask_resized
            data[key] = load(data[key], self.size)[np.newaxis]
        return data


class StackResizedAnnotations(Transform):
    """Every observer mask of a key, resampled and stacked: (N_observers, 1, *size)."""

    def __init__(self, keys, size=RESIZE_SIZE):
        self.keys = keys
        self.size = size

    def __call__(self, data):
        for key in self.keys:
            if isinstance(data[key], list):
                data[key] = np.stack(
                    [load_mask_resized(p, self.size)[np.newaxis] for p in data[key]], axis=0)
        return data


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


# --------------------------
# Dataset builder
# --------------------------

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


# --------------------------
# Dataloaders
# --------------------------

DEFAULT_CACHE_ROOT = os.path.join(r"C:\Users\Gustav\PycharmProjects\PythonProject", "monai_cache")


def resolve_cache_root(cache_root=None):
    """Cache location: the argument, else $LUNDPROBE_CACHE, else the local default."""
    return cache_root or os.environ.get("LUNDPROBE_CACHE") or DEFAULT_CACHE_ROOT


def get_dataloaders(
        root_dir,
        batch_size=2,
        num_workers=0,
        dataset_type="basePart",
        min_annotations=1,
        target_class="prostate",   # "prostate" | "urethra" | "rectum"
        annotator=None,            # if set, keep only this annotator's masks
        cache_root=None,           # see resolve_cache_root
):

    assert target_class in ("prostate", "urethra", "rectum", None)

    all_data = build_dataset_dicts(
        root_dir, dataset_type=dataset_type, min_annotations=min_annotations,
        annotator=annotator,
    )

    from dataloader_crop import SelectOrganSoftLabel   # here: dataloader_crop imports this module

    cache_dir = resize_cache_dir(cache_root)

    if dataset_type == "basePart":
        train_data = all_data["train"]
        val_data   = all_data["val"]

        keys = ["image"] + MASK_KEYS
        # Image: T2 / median body intensity, 0 outside the body (load_t2_resized);
        # masks: voxel fractions (load_mask_resized).
        base_transforms = Compose([
            LoadResizedd(keys=keys),
            EnsureTyped(keys=keys),
        ])

        if target_class is None:
            label_setup      = [ConcatItemsd(keys=MASK_KEYS, name="label", dim=0)]
            val_label_setup  = [ConcatItemsd(keys=MASK_KEYS, name="label", dim=0)]
            aug_spatial_keys = keys
            aug_final_keys   = ["image", "label"]
        else:
            label_setup      = [SelectOrganSoftLabel(target_class)]
            val_label_setup  = [SelectOrganSoftLabel(target_class)]
            aug_spatial_keys = ["image", target_class]
            aug_final_keys   = ["image", "label"]

        aug_transforms = Compose([
            RandFlipd(keys=aug_spatial_keys, prob=0.5, spatial_axis=0),
            # In-plane only (the third angle turns the axial plane; out-of-plane
            # rotations would mix the thick slices), as in DrDryg's set-up:
            # rotation +-15 deg and scale +-10 %. Masks are resampled bilinearly
            # so they stay fractions; the image keeps border padding.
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
            ToTensord(keys=aug_final_keys),
        ])

        val_post_transforms = Compose(
            val_label_setup + [ToTensord(keys=["image", "label"])]
        )

        train_persistent = PersistentDataset(
            data=train_data,
            transform=base_transforms,
            cache_dir=os.path.join(cache_dir, "train"),
        )
        val_persistent = PersistentDataset(
            data=val_data,
            transform=base_transforms,
            cache_dir=os.path.join(cache_dir, "val"),
        )

        train_ds = AugmentedDataset(train_persistent, aug_transforms)
        val_ds   = AugmentedDataset(val_persistent,   val_post_transforms)

        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=True, persistent_workers=False,
        )
        val_loader = DataLoader(
            val_ds, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=True, persistent_workers=False,
        )

        return train_loader, val_loader

    # -----------------------------------------------------------------------
    # extendedPart (test) — all masks kept as stacked annotations
    # -----------------------------------------------------------------------
    # Same resampling and intensity normalisation as train/val.
    else:
        test_transforms = Compose([
            LoadResizedd(keys=["image"]),
            StackResizedAnnotations(keys=MASK_KEYS),
            ToTensord(keys=["image"] + MASK_KEYS),
        ])

        test_ds = PersistentDataset(
            data=all_data["test"],
            transform=test_transforms,
            cache_dir=os.path.join(cache_dir, "test"),
        )

        return DataLoader(
            test_ds, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=True,
        )

def resize_cache_dir(cache_root=None):
    """Cache folder of this preprocessing. PersistentDataset keys its cache on the
    data dicts (file paths) only, not on the transforms, so every preprocessing
    change needs its own folder:
      _frac    exact area resampling, masks kept as voxel fractions
      _t2med   T2 / median body intensity, 0 outside the body
    (the older "shared" cache holds min-max scaled images and nearest-neighbour masks)."""
    cache_dir = os.path.join(resolve_cache_root(cache_root), "shared_frac_t2med")
    os.makedirs(cache_dir, exist_ok=True)
    return cache_dir


def get_val_patient_loader(root_dir, organs=("prostate", "urethra"), cache_root=None,
                           num_workers=0, annotator=None):
    """The validation split (basePart, same split as get_dataloaders) one
    PATIENT per item, with every annotator's mask of each organ:
    {"image": (1, 1, H, W, D), organ: (1, N_annotators, 1, H, W, D)}. The
    target of DrDryg-style validation is their mean (the rater mean), scored
    on the whole volume without augmentation. With `annotator`, only the
    patients that annotator delineated and only their mask (ensemble members)."""
    val_entries = build_dataset_dicts(root_dir, dataset_type="basePart", annotator=annotator)["val"]
    patients = {}
    for e in val_entries:                    # one entry per (patient, annotator)
        p = patients.setdefault(e["image"], {"image": e["image"], **{o: [] for o in organs}})
        for o in organs:
            p[o].append(e[o])
    transforms = Compose([
        LoadResizedd(keys=["image"]),
        StackResizedAnnotations(keys=list(organs)),
        ToTensord(keys=["image", *organs]),
    ])
    ds = PersistentDataset(data=list(patients.values()), transform=transforms,
                           cache_dir=os.path.join(resize_cache_dir(cache_root), "val_patients"))
    return DataLoader(ds, batch_size=1, shuffle=False, num_workers=num_workers, pin_memory=False)
