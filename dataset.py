"""
dataset.py

PyTorch Dataset for PlantVillage, loading directly from the Hugging Face repo
(mohanty/PlantVillage) via huggingface_hub. Does NOT use datasets.load_dataset
or plant_village.py, since HF datasets>=4.0 no longer supports script-based
loading (trust_remote_code was removed entirely, not just deprecated).

Targets returned per sample:
1. disease_label   -> full class index (e.g. Tomato___Late_blight)
2. health_label     -> binary, 0 = healthy, 1 = diseased
3. severity_label   -> coarse severity bucket. PlantVillage has no real severity
                       annotations, so this is a placeholder you must fill in via
                       SEVERITY_MAP, or replace with a computed value later.
"""

import os
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
from huggingface_hub import hf_hub_download


REPO_ID = "mohanty/PlantVillage"
REPO_TYPE = "dataset"

# Local cache folder for downloaded/extracted files
CACHE_DIR = Path(__file__).resolve().parent / "hf_cache"

# Severity mapping per disease name (the part after "___" in the class name).
# "healthy" always maps to "none". Edit this once you decide your severity scheme.
SEVERITY_MAP = {
    "healthy": "none",
}

    
def parse_label(class_name):
    """
    Split a PlantVillage class name like 'Tomato___Late_blight' into
    crop, disease, is_healthy flag, and severity bucket.
    """
    if "___" in class_name:
        crop, disease = class_name.split("___", 1)
    else:
        crop, disease = "unknown", class_name

    is_healthy = disease.lower() == "healthy"
    severity = "none" if is_healthy else SEVERITY_MAP.get(disease, "unknown")

    return crop, disease, is_healthy, severity


def _download_repo_files():
    """
    Download data.zip and leaf-map.json directly from the HF repo.
    Returns paths to the extracted data folder and the leaf map file.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    data_zip_path = hf_hub_download(
        repo_id=REPO_ID, repo_type=REPO_TYPE, filename="data.zip", cache_dir=CACHE_DIR
    )
    leaf_map_path = hf_hub_download(
        repo_id=REPO_ID, repo_type=REPO_TYPE,
        filename="leaf_grouping/leaf-map.json", cache_dir=CACHE_DIR
    )

    extract_dir = CACHE_DIR / "data_extracted"
    if not extract_dir.exists() or not any(extract_dir.iterdir()):
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(data_zip_path, "r") as zf:
            zf.extractall(extract_dir)

    return extract_dir, leaf_map_path


def _download_split_file(config_name, split):
    """
    Download splits/<config_name>_<split>.txt (e.g. splits/color_train.txt).
    """
    filename = f"splits/{config_name}_{split}.txt"
    return hf_hub_download(
        repo_id=REPO_ID, repo_type=REPO_TYPE, filename=filename, cache_dir=CACHE_DIR
    )


class PlantVillageDataset(Dataset):
    def __init__(self, split="train", config_name="color", transform=None, image_size=224):
        """
        split: "train" or "test"
        config_name: "color", "grayscale", or "segmented"
        transform: torchvision transform applied to the PIL image before returning
        image_size: used only when no transform is given, for a basic resize + tensor
        """
        assert split in ("train", "test"), "Only train and test splits are defined"

        self.transform = transform
        self.image_size = image_size

        data_dir, leaf_map_path = _download_repo_files()
        split_file_path = _download_split_file(config_name, split)

        # Load leaf id map, used to trace images back to the same physical leaf
        self.leaf_map = {}
        if os.path.exists(leaf_map_path):
            with open(leaf_map_path, "r") as f:
                self.leaf_map = json.load(f)

        # Read list of relative image paths for this split
        with open(split_file_path, "r") as f:
            file_list = [line.strip() for line in f if line.strip()]

        self.samples = []
        class_name_set = set()

        for file_rel_path in file_list:
            # Expected format: raw/<config_name>/<class_name>/<filename>
            parts = file_rel_path.split("/")
            if len(parts) < 4:
                continue

            class_name = parts[2]
            file_name = parts[3]

            image_path = os.path.join(data_dir, file_rel_path)
            leaf_id = self._resolve_leaf_id(file_name, class_name)

            self.samples.append({
                "image_path": image_path,
                "class_name": class_name,
                "leaf_id": leaf_id,
            })
            class_name_set.add(class_name)

        # Build label vocab from classes actually present in this split
        self.disease_classes = sorted(class_name_set)
        self.disease_to_idx = {name: i for i, name in enumerate(self.disease_classes)}

        # Build severity vocab
        severities = sorted({parse_label(name)[3] for name in self.disease_classes})
        self.severity_to_idx = {sev: i for i, sev in enumerate(severities)}

    def _resolve_leaf_id(self, file_name, class_name):
        """
        Map an image filename back to a leaf id using leaf-map.json.
        Falls back to a filename-derived id if no match is found.
        """
        image_identifier = file_name.replace("_final_masked", "")
        if "___" in image_identifier:
            image_identifier = image_identifier.split("___")[-1]

        image_identifier = image_identifier.split("copy")[0]
        for ext in (".jpg", ".JPG", ".png", ".PNG"):
            image_identifier = image_identifier.replace(ext, "")
        image_identifier = image_identifier.strip()

        lookup_key = image_identifier.lower().strip()

        if lookup_key in self.leaf_map:
            suggestions = self.leaf_map[lookup_key]
            if len(suggestions) == 1:
                return suggestions[0]
            for suggestion in suggestions:
                if class_name in suggestion:
                    return suggestion
            return f"fallback_{image_identifier}"

        return f"fallback_{image_identifier}"

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        img = Image.open(sample["image_path"]).convert("RGB")
        class_name = sample["class_name"]
        crop, disease, is_healthy, severity = parse_label(class_name)

        if self.transform:
            img = self.transform(img)
        else:
            img = img.resize((self.image_size, self.image_size))
            img = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0

        return {
            "image": img,
            "disease_label": torch.tensor(self.disease_to_idx[class_name], dtype=torch.long),
            "health_label": torch.tensor(0 if is_healthy else 1, dtype=torch.long),
            "severity_label": torch.tensor(self.severity_to_idx[severity], dtype=torch.long),
            "crop": crop,
            "disease": disease,
            "leaf_id": sample["leaf_id"],
        }


if __name__ == "__main__":
    train_ds = PlantVillageDataset(split="train")
    test_ds = PlantVillageDataset(split="test")

    print(f"Train samples: {len(train_ds)}")
    print(f"Test samples: {len(test_ds)}")
    print(f"Number of disease classes: {len(train_ds.disease_classes)}")
    print(f"Severity buckets: {list(train_ds.severity_to_idx.keys())}")

    sample = train_ds[0]
    print(f"Image shape: {sample['image'].shape}")
    print(f"Disease label: {sample['disease_label'].item()}")
    print(f"Health label: {sample['health_label'].item()}")
    print(f"Severity label: {sample['severity_label'].item()}")
    print(f"Crop: {sample['crop']}, Disease: {sample['disease']}")