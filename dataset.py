"""
dataset.py

PyTorch Dataset for the crop disease/stress model -- the PRIORITY model.
Loads locally downloaded OLID I folders (bitter_gourd__*, cucumber__*).

Expected folder layout (flat, exactly what you download manually from
kaggle.com/datasets/raiaone/olid-i, no train/test split provided by OLID):

    <root>/bitter_gourd__DM/*.JPG
    <root>/bitter_gourd__healthy/*.JPG
    <root>/bitter_gourd__JAS/*.JPG
    <root>/bitter_gourd__K/*.JPG
    <root>/bitter_gourd__K_Mg/*.JPG
    <root>/bitter_gourd__LS/*.JPG
    <root>/bitter_gourd__N_K/*.JPG
    <root>/cucumber__healthy/*.JPG
    <root>/cucumber__K/*.JPG
    <root>/cucumber__N/*.JPG
    <root>/cucumber__N_K/*.JPG

Since OLID ships no train/test split, this loader builds one itself: a
stratified per-class random split with a fixed seed, so it's reproducible
across runs and the same images always land in the same split.

Stress code meanings (confirm the unverified ones against OLID I paper
Table 1 if you need them for a report, don't take these as certain):
    DM       -> Downy Mildew (disease)
    JAS      -> Jassid damage (pest) -- confirmed by user
    LS       -> Leaf Spot (disease), unverified guess
    K        -> Potassium deficiency, unverified guess
    N        -> Nitrogen deficiency, unverified guess
    K_Mg     -> Potassium + Magnesium deficiency, unverified guess
    N_K      -> Nitrogen + Potassium deficiency, unverified guess
    healthy  -> no stress

Images are native 3024x3024, ~1.5MB each. See transforms.py for resize
handling. Decoding + resizing a 3024x3024 JPEG every epoch is real CPU
overhead across many epochs -- if training feels slow, the fix is to
pre-resize the whole folder to disk once (e.g. 400x400) rather than
resizing on the fly every epoch. Ask if you want that preprocessing script.
"""

import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image


# Point this at wherever you put the manually downloaded + cleaned folders.
DEFAULT_ROOT = Path(__file__).resolve().parent / "data" / "olid_disease"

VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")

# Known typos in folder names, add more here if you spot any while renaming.
CROP_NAME_FIXES = {
    "bittergourd": "bitter_gourd",
}


def parse_label(folder_name):
    """
    Split 'bitter_gourd__N_K' into crop='bitter_gourd', stress_code='N_K'.
    Double underscore is the separator since crop names contain single
    underscores themselves (bitter_gourd, bottle_gourd, etc).
    """
    if "__" in folder_name:
        crop, stress_code = folder_name.split("__", 1)
    else:
        crop, stress_code = folder_name, "unknown"

    crop = crop.lower()
    crop = CROP_NAME_FIXES.get(crop, crop)
    is_healthy = stress_code.lower() == "healthy"
    severity = "none"

    return crop, stress_code, is_healthy, severity


class CropDiseaseDataset(Dataset):
    def __init__(self, split="train", root=DEFAULT_ROOT, transform=None,
                 image_size=224, crop_filter=None, val_fraction=0.15, seed=42):
        """
        split: "train" or "test"
        root: local path to the folder containing crop__stress_code folders
        crop_filter: optional list of lowercase crop names to keep,
                     e.g. ["bitter_gourd", "cucumber"]. None keeps everything found.
        val_fraction: fraction of each class held out as "test" (stratified per class)
        seed: fixed seed so the same images always land in the same split
        """
        assert split in ("train", "test")

        self.transform = transform
        self.image_size = image_size

        root = Path(root)
        if not root.exists():
            raise FileNotFoundError(
                f"{root} does not exist. Point 'root' at the folder containing "
                f"your bitter_gourd__*/cucumber__* folders."
            )

        class_dirs = sorted(p for p in root.iterdir() if p.is_dir())

        self.samples = []
        class_name_set = set()
        rng = random.Random(seed)

        for class_dir in class_dirs:
            crop, stress_code, is_healthy, severity = parse_label(class_dir.name)

            if crop_filter is not None and crop not in crop_filter:
                continue

            image_paths = sorted(
                p for p in class_dir.iterdir() if p.suffix in VALID_EXTENSIONS
            )
            if not image_paths:
                continue

            shuffled = image_paths[:]
            rng.shuffle(shuffled)
            split_point = int(len(shuffled) * (1 - val_fraction))
            split_paths = shuffled[:split_point] if split == "train" else shuffled[split_point:]

            class_name = class_dir.name

            for image_path in split_paths:
                self.samples.append({
                    "image_path": str(image_path),
                    "class_name": class_name,
                    "crop": crop,
                    "stress_code": stress_code,
                    "is_healthy": is_healthy,
                })
                class_name_set.add(class_name)

        if not self.samples:
            raise RuntimeError(
                f"No images found for split '{split}' with crop_filter={crop_filter} "
                f"under {root}. Check folder names."
            )

        self.disease_classes = sorted(class_name_set)
        self.disease_to_idx = {name: i for i, name in enumerate(self.disease_classes)}
        self.severity_to_idx = {"none": 0}

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        img = Image.open(sample["image_path"]).convert("RGB")

        if self.transform:
            img = self.transform(img)
        else:
            img = img.resize((self.image_size, self.image_size))
            img = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0

        return {
            "image": img,
            "disease_label": torch.tensor(self.disease_to_idx[sample["class_name"]], dtype=torch.long),
            "health_label": torch.tensor(0 if sample["is_healthy"] else 1, dtype=torch.long),
            "severity_label": torch.tensor(0, dtype=torch.long),
            "crop": sample["crop"],
            "disease": sample["stress_code"],
            "leaf_id": Path(sample["image_path"]).name,
        }


# Alias kept so train.py / inference.py can import this name unchanged
# regardless of which concrete dataset backs the pipeline.
PlantVillageDataset = CropDiseaseDataset


if __name__ == "__main__":
    train_ds = CropDiseaseDataset(split="train")
    test_ds = CropDiseaseDataset(split="test")

    print(f"train samples: {len(train_ds)}")
    print(f"test samples: {len(test_ds)}")
    print(f"classes found: {train_ds.disease_classes}")

    sample = train_ds[0]
    print(f"image shape: {sample['image'].shape}")
    print(f"crop: {sample['crop']}, stress_code: {sample['disease']}, health_label: {sample['health_label'].item()}")