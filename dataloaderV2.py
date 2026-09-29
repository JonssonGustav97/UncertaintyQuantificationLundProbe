import os
import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    ScaleIntensityd,
    ConcatItemsd,
    ToTensord,
    ResizeD,
    RandFlipd,
    RandAffined,
    RandGaussianNoised,
    RandGaussianSmoothd,
    RandScaleIntensityd,
    RandShiftIntensityd,
    EnsureTyped,
)
from monai.transforms import Resize
from monai.data import DataLoader
from monai.transforms.transform import Transform, MapTransform
from monai.data import PersistentDataset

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

    cache_dir = os.path.join(resolve_cache_root(cache_root), "shared")
    os.makedirs(cache_dir, exist_ok=True)

    if dataset_type == "basePart":
        train_data = all_data["train"]
        val_data   = all_data["val"]

        base_transforms = Compose([
            LoadImaged(
                keys=["image", "prostate", "urethra", "rectum"],
                dtype=np.float32,
            ),
            EnsureChannelFirstd(keys=["image", "prostate", "urethra", "rectum"]),
            ScaleIntensityd(keys=["image"]),
            ResizeD(keys=["image"],
                    spatial_size=(256, 256, 64), mode="trilinear"),
            ResizeD(keys=["prostate", "urethra", "rectum"],
                    spatial_size=(256, 256, 64), mode="nearest"),
            EnsureTyped(keys=["image", "prostate", "urethra", "rectum"]),
        ])
        mask_keys = ["prostate", "urethra", "rectum"]

        if target_class is None:
            label_setup      = [ConcatItemsd(keys=mask_keys, name="label", dim=0)]
            val_label_setup  = [ConcatItemsd(keys=mask_keys, name="label", dim=0)]
            aug_spatial_keys = ["image", "prostate", "urethra", "rectum"]
            aug_final_keys   = ["image", "label"]
        else:
            label_setup      = [SelectOrganLabel(target_class)]
            val_label_setup  = [SelectOrganLabel(target_class)]
            aug_spatial_keys = ["image", target_class]
            aug_final_keys   = ["image", "label"]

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
    else:
        class StackAnnotations(Transform):
            def __init__(self, keys):
                self.keys = keys

            def __call__(self, data):
                for key in self.keys:
                    paths = data[key]
                    if isinstance(paths, list):
                        masks = []
                        for p in paths:
                            arr = nib.load(p).get_fdata()
                            if arr.ndim == 3:
                                arr = arr[np.newaxis, ...]
                            masks.append(arr)
                        data[key] = np.stack(masks, axis=0)
                return data

        class ResizeAnnotationsd(MapTransform):
            def __init__(self, keys, spatial_size):
                super().__init__(keys)
                self.spatial_size = spatial_size
                self.resizer = Resize(spatial_size=spatial_size, mode="nearest")

            def __call__(self, data):
                for key in self.keys:
                    if key in data:
                        ann     = data[key]
                        resized = [self.resizer(ann[i]) for i in range(ann.shape[0])]
                        data[key] = np.stack(resized, axis=0)
                return data

        test_transforms = Compose([
            LoadImaged(keys=["image"]),
            StackAnnotations(keys=["prostate", "urethra", "rectum"]),
            EnsureChannelFirstd(keys=["image"]),
            EnsureTyped(keys=["image"], track_meta=True),
            ScaleIntensityd(keys=["image"]),
            ResizeD(keys=["image"], spatial_size=(256, 256, 64), mode="trilinear"),
            ResizeAnnotationsd(
                keys=["prostate", "urethra", "rectum"],
                spatial_size=(256, 256, 64),
            ),
            ToTensord(keys=["image", "prostate", "urethra", "rectum"]),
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