import os
import nibabel as nib
import numpy as np
import torch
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
    RandRotate90d,
    EnsureTyped,
)
from monai.transforms import Resize
from monai.data import DataLoader
from monai.transforms.transform import Transform, MapTransform
from monai.data import PersistentDataset

# --------------------------
# Helper functions
# --------------------------


def find_file_with_extensions(folder, basename, exts=(".nii", ".nii.gz")):
    """Return the first existing file with one of the given extensions."""
    for ext in exts:
        path = os.path.join(folder, f"{basename}{ext}")
        if os.path.exists(path):
            return path
    return None


class LoadMeanMaskd(Transform):
    """Load multiple mask files and return their mean (soft mask)."""

    def __init__(self, keys):
        self.keys = keys

    def __call__(self, data):
        for key in self.keys:
            paths = data[key]
            if isinstance(paths, list):
                masks = [nib.load(p).get_fdata() for p in paths]
                data[key] = np.mean(masks, axis=0)
        return data


# --------------------------
# Dataset builder
# --------------------------
def build_dataset_dicts(
    root_dir, val_ratio=0.2, seed=42, dataset_type="basePart", min_annotations=1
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
            mr_folder = os.path.join(root_dir, patient, "MR_StorT2")
            observer_folder = os.path.join(mr_folder, "observerData")

            image_path = find_file_with_extensions(mr_folder, "image")

            if image_path is None:
                print(f"[Skip] No image for {patient}")
                continue

            files = os.listdir(mr_folder)
            prostate_masks = [
                f for f in files if f.lower().startswith("mask_prostate_")
            ]

            urethra_masks = [f for f in files if f.lower().startswith("mask_urethra_")]

            if len(prostate_masks) < min_annotations:
                print(f"[Skip] {patient} prostate < {min_annotations}")
                continue

            # ---------------------------------
            # TEST DATASET (extendedPart)
            # ---------------------------------
            if dataset_type == "extendedPart":
                rectum_masks = []
                if os.path.exists(observer_folder):
                    rectum_masks = [
                        f
                        for f in os.listdir(observer_folder)
                        if f.lower().startswith("mask_rectum_step2_obs")
                    ]

                    if len(rectum_masks) < min_annotations:
                        print(f"[Skip] {patient} rectum < {min_annotations}")
                        continue

                data.append(
                    {
                        "image": image_path,
                        "prostate": [
                            os.path.join(mr_folder, f) for f in prostate_masks
                        ],
                        "urethra": [os.path.join(mr_folder, f) for f in urethra_masks],
                        "rectum": [
                            os.path.join(observer_folder, f) for f in rectum_masks
                        ],
                    }
                )

            # ---------------------------------
            # TRAIN / VAL DATASET (basePart)
            # ---------------------------------
            else:

                rectum_path = find_file_with_extensions(mr_folder, "mask_Rectum")

                if rectum_path is None:
                    print(f"[Skip] No rectum mask for {patient}")
                    continue

                for prostate_mask in prostate_masks:

                    name = (
                        prostate_mask.lower()
                        .replace("mask_prostate_", "")
                        .replace(".nii.gz", "")
                        .replace(".nii", "")
                    )

                    urethra_match = [f for f in urethra_masks if name in f.lower()]

                    if len(urethra_match) == 0:
                        continue

                    urethra_mask = urethra_match[0]

                    data.append(
                        {
                            "image": image_path,
                            "prostate": os.path.join(mr_folder, prostate_mask),
                            "urethra": os.path.join(mr_folder, urethra_mask),
                            "rectum": rectum_path,
                        }
                    )

        return data

    all_data = {k: collect_samples(v) for k, v in dataset_splits.items()}

    for k, v in all_data.items():
        print(f"[Info] {k} samples: {len(v)}")

    return all_data


# --------------------------
# Dataloaders
# --------------------------


def get_dataloaders(
    root_dir, batch_size=2, num_workers=0, dataset_type="basePart", min_annotations=1
):
    """
    Returns MONAI DataLoaders.
    dataset_type: "basePart" -> train/val with single rectum mask
                  "extendedPart" -> test with multiple observer masks (mean)
    """
    all_data = build_dataset_dicts(
        root_dir, dataset_type=dataset_type, min_annotations=min_annotations
    )
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    cache_dir = os.path.join("database", "monai_cache")
    os.makedirs(cache_dir, exist_ok=True)

    if dataset_type == "basePart":
        train_data = all_data["train"]
        val_data = all_data["val"]

        # --- Training transforms ---
        train_transforms = Compose(
            [
                LoadImaged(
                    keys=["image", "prostate", "urethra", "rectum"],
                    dtype=np.float32,
                ),
                EnsureChannelFirstd(keys=["image", "prostate", "urethra", "rectum"]),
                ScaleIntensityd(keys=["image"]),
                ResizeD(keys=["image"], spatial_size=(256, 256, 64), mode="trilinear"),
                ResizeD(
                    keys=["prostate", "urethra", "rectum"],
                    spatial_size=(256, 256, 64),
                    mode="nearest",
                ),
                RandFlipd(
                    keys=["image", "prostate", "urethra", "rectum"],
                    prob=0.5,
                    spatial_axis=0,
                ),
                RandFlipd(
                    keys=["image", "prostate", "urethra", "rectum"],
                    prob=0.5,
                    spatial_axis=1,
                ),
                RandFlipd(
                    keys=["image", "prostate", "urethra", "rectum"],
                    prob=0.5,
                    spatial_axis=2,
                ),
                RandRotate90d(
                    keys=["image", "prostate", "urethra", "rectum"], prob=0.5, max_k=3
                ),
                ConcatItemsd(
                    keys=["prostate", "urethra", "rectum"], name="label", dim=0
                ),
                ToTensord(keys=["image", "label"]),
            ]
        )

        # --- Validation transforms ---
        val_transforms = Compose(
            [
                LoadImaged(
                    keys=["image", "prostate", "urethra", "rectum"],
                    dtype=np.float32,
                ),
                EnsureChannelFirstd(keys=["image", "prostate", "urethra", "rectum"]),
                EnsureTyped(keys=["image"], track_meta=True),
                ScaleIntensityd(keys=["image"]),
                ResizeD(keys=["image"], spatial_size=(256, 256, 64), mode="trilinear"),
                ResizeD(
                    keys=["prostate", "urethra", "rectum"],
                    spatial_size=(256, 256, 64),
                    mode="nearest",
                ),
                ConcatItemsd(
                    keys=["prostate", "urethra", "rectum"], name="label", dim=0
                ),
                ToTensord(keys=["image", "label"]),
            ]
        )

        train_ds = PersistentDataset(
            data=train_data,
            transform=train_transforms,
            cache_dir=os.path.join(cache_dir, "train"),
        )

        val_ds = PersistentDataset(
            data=val_data,
            transform=val_transforms,
            cache_dir=os.path.join(cache_dir, "val"),
        )

        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=False,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=False,
        )

        return train_loader, val_loader

    else:

        class StackAnnotations(Transform):
            """
            Stack multiple GT masks into shape:
            (N_annotations, C, H, W, D)
            """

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
                        ann = data[key]  # (N, 1, H, W, D)

                        resized = []
                        for i in range(ann.shape[0]):
                            resized.append(self.resizer(ann[i]))

                        data[key] = np.stack(resized, axis=0)

                return data

        test_data = all_data["test"]

        test_transforms = Compose(
            [
                LoadImaged(
                    keys=["image"],
                ),
                StackAnnotations(keys=["prostate", "urethra", "rectum"]),
                EnsureChannelFirstd(keys=["image"]),
                EnsureTyped(keys=["image"], track_meta=True),
                ScaleIntensityd(keys=["image"]),
                ResizeD(keys=["image"], spatial_size=(256, 256, 64), mode="trilinear"),
                ResizeAnnotationsd(
                    keys=["prostate", "urethra", "rectum"], spatial_size=(256, 256, 64)
                ),
                ToTensord(keys=["image", "prostate", "urethra", "rectum"]),
            ]
        )

        test_ds = PersistentDataset(
            data=test_data,
            transform=test_transforms,
            cache_dir=os.path.join(cache_dir, "test"),
        )

        test_loader = DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        )

        return test_loader
