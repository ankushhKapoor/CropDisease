"""
dataset.py

PyTorch Dataset for the Kaggle "Fresh and Stale Classification" dataset
(swoyam2609/fresh-and-stale-classification), downloaded via kagglehub.

Folder layout expected:
    <root>/train/<class_name>/*.jpg
    <root>/test/<class_name>/*.jpg

class_name looks like "freshapple", "rottenokra", "freshpatato" (typo in
source data), etc. We split that into (state, crop) and normalize known
typos via CROP_NAME_FIXES.

Targets returned per sample, kept identical in shape to the old
PlantVillage-based dataset so model.py and train.py need no changes:
1. disease_label -> index over the full class_name vocabulary (e.g. freshokra, rottenokra)
2. health_label   -> binary, 0 = fresh, 1 = rotten
3. severity_label -> placeholder, always "none" (no severity concept here)
"""

import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image

import kagglehub


KAGGLE_DATASET_ID = "swoyam2609/fresh-and-stale-classification"

VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")

# Known typos / inconsistent spellings in the source folder names.
# Add more here as you find them.
CROP_NAME_FIXES = {
    "patato": "potato",
    "capsicum": "bellpepper",
    "bittergroud": "bitter_gourd",
    "bittergourd": "bitter_gourd",
}


def parse_label(class_name):
    """
    Split a folder name like 'rottenokra' into state (fresh/rotten) and crop,
    applying typo fixes to the crop name. Kept as 'parse_label' so any code
    that imported this name from the old dataset.py keeps working.
    """
    lower = class_name.lower()

    if lower.startswith("fresh"):
        state = "fresh"
        crop = lower[len("fresh"):]
    elif lower.startswith("rotten"):
        state = "rotten"
        crop = lower[len("rotten"):]
    else:
        state = "unknown"
        crop = lower

    crop = CROP_NAME_FIXES.get(crop, crop)
    is_healthy = state == "fresh"
    severity = "none"

    return crop, state, is_healthy, severity


def _download_dataset(local_root=None):
    if local_root is not None:
        return Path(local_root)
    path = kagglehub.dataset_download(KAGGLE_DATASET_ID)
    return Path(path)


def _find_split_dir(root, split):
    """
    kagglehub sometimes nests an extra folder inside the download path, and
    the split folder's case can vary (e.g. 'Train' instead of 'train').
    Search a couple levels deep, case-insensitively.
    """
    direct = root / split
    if direct.exists():
        return direct

    split_lower = split.lower()
    for candidate in root.rglob("*"):
        if candidate.is_dir() and candidate.name.lower() == split_lower:
            return candidate

    raise FileNotFoundError(f"Could not find a '{split}' folder under {root}")


class FreshRottenDataset(Dataset):
    def __init__(self, split="train", transform=None, image_size=224, crop_filter=None, local_root=None):
        """
        split: "train" or "test"
        transform: torchvision transform applied to the PIL image before returning
        image_size: used only when no transform is given, for a basic resize + tensor
        crop_filter: optional list of crop names (post typo-fix, lowercase) to keep,
                     e.g. ["okra", "bittergourd", "cucumber"]. None keeps everything.
        local_root: if you've already downloaded + manually reorganized the data
                    into train/<class_name>/ yourself, point this at that folder
                    to skip kagglehub entirely.
        """
        assert split in ("train", "test"), "Only train and test splits are defined"

        self.transform = transform
        self.image_size = image_size

        root = _download_dataset(local_root=local_root)
        split_dir = _find_split_dir(root, split)

        self.samples = []
        class_name_set = set()

        for class_dir in sorted(split_dir.iterdir()):
            if not class_dir.is_dir():
                continue

            raw_class_name = class_dir.name
            crop, state, is_healthy, severity = parse_label(raw_class_name)

            if crop_filter is not None and crop not in crop_filter:
                continue

            normalized_class_name = f"{state}{crop}"

            for image_path in class_dir.iterdir():
                if image_path.suffix not in VALID_EXTENSIONS:
                    continue

                self.samples.append({
                    "image_path": str(image_path),
                    "class_name": normalized_class_name,
                    "crop": crop,
                    "state": state,
                })
                class_name_set.add(normalized_class_name)

        if not self.samples:
            raise RuntimeError(
                f"No images found for split '{split}' with crop_filter={crop_filter}. "
                f"Check folder names under {split_dir}."
            )

        self.disease_classes = sorted(class_name_set)
        self.disease_to_idx = {name: i for i, name in enumerate(self.disease_classes)}

        self.severity_to_idx = {"none": 0}

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        img = Image.open(sample["image_path"]).convert("RGB")
        class_name = sample["class_name"]
        crop = sample["crop"]
        state = sample["state"]
        is_healthy = state == "fresh"

        if self.transform:
            img = self.transform(img)
        else:
            img = img.resize((self.image_size, self.image_size))
            img = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0

        return {
            "image": img,
            "disease_label": torch.tensor(self.disease_to_idx[class_name], dtype=torch.long),
            "health_label": torch.tensor(0 if is_healthy else 1, dtype=torch.long),
            "severity_label": torch.tensor(self.severity_to_idx["none"], dtype=torch.long),
            "crop": crop,
            "disease": state,
            "leaf_id": os.path.basename(sample["image_path"]),
        }


# Backwards-compat alias so other scripts (inference.py, train.py) that do
# `from dataset import PlantVillageDataset` keep working without edits.
PlantVillageDataset = FreshRottenDataset


if __name__ == "__main__":
    crop_filter = ["bitter_gourd", "cucumber", "bellpepper"]

    train_ds = FreshRottenDataset(split="train", crop_filter=crop_filter)
    test_ds = FreshRottenDataset(split="test", crop_filter=crop_filter)

    print(f"Train samples: {len(train_ds)}")
    print(f"Test samples: {len(test_ds)}")
    print(f"Classes found: {train_ds.disease_classes}")

    sample = train_ds[0]
    print(f"Image shape: {sample['image'].shape}")
    print(f"Disease label: {sample['disease_label'].item()}")
    print(f"Health label: {sample['health_label'].item()}")
    print(f"Crop: {sample['crop']}, State: {sample['disease']}")