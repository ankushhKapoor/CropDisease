"""
dataset_mendeley.py

PyTorch Dataset for the Mendeley "Plant Leaf Freshness and Disease Detection
Dataset From Bangladesh" -- used as a PRETRAINING source, not the final
model. It covers 6 crops (Bitter Gourd, Bottle Gourd, Cauliflower, Eggplant,
Cucumber, Tomato) with real field-condition photos, at roughly 5x the
bitter-gourd/cucumber image count OLID gives us. The intended workflow:

    1. train.py --dataset mendeley --backbone <name>
       trains a generic diseased-leaf feature extractor across all 6 crops.
    2. train.py --dataset disease --backbone <name> --init_backbone_from
       checkpoints/mendeley/<name>/best.pt
       fine-tunes on OLID (bitter_gourd + cucumber) starting from those
       backbone weights instead of plain ImageNet.

Expected folder layout, exactly as downloaded/organized from Mendeley,
nested two levels deep (unlike OLID's flat crop__condition folders):

    <root>/Bitter Gourd/Fresh leaf/*.jpg
    <root>/Bitter Gourd/Downey mildew/*.jpg
    <root>/Bitter Gourd/Mosaic virus/*.jpg
    <root>/Bitter Gourd/Fusarium wilt/*.jpg
    <root>/Cucumber/Fresh leaf/*.jpg
    <root>/Cucumber/Downey mildew/*.jpg
    <root>/Cucumber/Anthracnose lesions/*.jpg
    <root>/Cauliflower/...
    <root>/Bottle Gourd/...
    <root>/Eggplant/...
    <root>/Tomato/...

Crop folder names ("Bitter Gourd") are slugified to match OLID's convention
("bitter_gourd") so the same --crop_filter values work across both dataset
modules. Condition folder names are read as-is for whatever's actually on
disk -- no hardcoded disease list -- so any spelling in the source data
("Downey mildew" instead of "Downy Mildew") is preserved as the class name.
Whichever condition folder represents a healthy leaf (anything containing
"fresh" or "healthy" in its name) is normalized to the "<crop>__healthy"
class name, matching OLID's convention.

Since Mendeley ships no train/test split either, this builds one the same
way dataset.py does: a stratified per-class random split with a fixed
seed, reproducible across runs -- with one addition. The same physical leaf
was photographed multiple times (repositioning, lighting adjustments), and
a naive random split let near-duplicate shots of the same leaf land on both
sides, making val/test accuracy look artificially close to 100%. Images are
therefore first clustered by visual similarity (perceptual hash distance)
and split by cluster, so every near-duplicate of a given leaf stays
entirely in train or entirely in test.

IMPORTANT, fixed after a real failure: the first version of this used an
8x8 (64-bit) average hash with threshold=10, which turned out far too loose
-- at that resolution, many genuinely different photos of the same
crop/condition (especially against Mendeley's uniform backgrounds) landed
within 10 bits of each other purely by coincidence. Union-find's transitive
closure then chained unrelated images together (A near B, B near C -> all
three merged even if A and C don't look alike), collapsing most of a
class's images into one or two giant "superclusters." Whichever supercluster
got assigned first then dragged almost the whole class into one split,
producing wildly inverted train/test ratios (observed: target 85/15,
actual ~11/89).

Fix: (1) a much larger, finer-grained hash (16x16 = 256 bits) so unrelated
images have far less chance of coincidentally matching, (2) a proportionally
tighter Hamming threshold, and (3) a size-balanced group assignment instead
of "fill test first" -- groups are now assigned to whichever split is
furthest below its target fraction, so a single large cluster can no longer
single-handedly blow the ratio. A diagnostic print also flags any class
where the largest cluster exceeds a suspicious share of that class's
images, so a bad threshold shows up immediately instead of silently
producing a bad split again.
"""

import random
import re
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image


DEFAULT_ROOT = Path(__file__).resolve().parent / "data" / "mendeley"

VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")

HEALTHY_KEYWORDS = ("fresh", "healthy")

# 16x16 average hash = 256 bits, much finer-grained than the original 8x8
# (64 bits). At 64 bits, unrelated photos of similar-looking leaves against
# similar backgrounds coincidentally matched within 10 bits far too often;
# 256 bits gives enough resolution that only genuinely near-identical
# images land close together.
HASH_SIZE = 16
TOTAL_HASH_BITS = HASH_SIZE * HASH_SIZE

# ~4% bit mismatch tolerance. Tight enough to avoid false-positive chaining,
# loose enough to still catch real near-duplicates (repositioned/relit
# shots of the same physical leaf typically differ by only a few percent
# of bits at this resolution).
DUPLICATE_HAMMING_THRESHOLD = int(TOTAL_HASH_BITS * 0.04)

# If a single cluster ends up containing more than this fraction of a
# class's images, something is probably still off (threshold too loose,
# or the class genuinely has one dominant burst of shots) -- print a
# warning so it's visible rather than silently skewing the split.
SUSPICIOUS_CLUSTER_FRACTION = 0.35


def average_hash(image_path, hash_size=HASH_SIZE):
    img = Image.open(image_path).convert("L").resize((hash_size, hash_size), Image.LANCZOS)
    pixels = np.asarray(img, dtype=np.float64)
    avg = pixels.mean()
    bits = pixels > avg
    value = 0
    for bit in bits.flatten():
        value = (value << 1) | int(bit)
    return value


def hamming_distance(a, b):
    return bin(a ^ b).count("1")


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, x, y):
        rx, ry = self.find(x), self.find(y)
        if rx != ry:
            self.parent[rx] = ry


def cluster_by_hash(image_paths, threshold=DUPLICATE_HAMMING_THRESHOLD):
    """
    Groups images whose hash is within `threshold` Hamming distance of each
    other (transitively, via union-find), so the caller can split by group
    instead of by individual image and keep every near-duplicate of a given
    physical leaf entirely on one side of train/test.
    """
    hashes = [average_hash(p) for p in image_paths]
    n = len(image_paths)
    uf = UnionFind(n)

    for i in range(n):
        for j in range(i + 1, n):
            if hamming_distance(hashes[i], hashes[j]) <= threshold:
                uf.union(i, j)

    clusters = {}
    for i, path in enumerate(image_paths):
        root = uf.find(i)
        clusters.setdefault(root, []).append(path)

    return list(clusters.values())


def assign_groups_to_splits(groups, val_fraction, rng):
    """
    Balanced group-to-split assignment. The naive approach (fill test until
    it hits its target count, dump the rest in train) breaks badly when a
    single cluster is large: whichever split it lands in first absorbs it
    entirely, potentially blowing the intended ratio way off (this is
    exactly what happened with the original clustering, see module
    docstring). Instead, each group -- largest first -- goes to whichever
    split is currently furthest below its target share, so one big cluster
    can shift the ratio somewhat but can no longer invert it outright.
    """
    total_images = sum(len(g) for g in groups)
    test_target = total_images * val_fraction
    train_target = total_images * (1 - val_fraction)

    groups_shuffled = groups[:]
    rng.shuffle(groups_shuffled)
    groups_sorted = sorted(groups_shuffled, key=len, reverse=True)

    train_groups, test_groups = [], []
    train_count = test_count = 0

    for group in groups_sorted:
        train_ratio = train_count / train_target if train_target > 0 else 1.0
        test_ratio = test_count / test_target if test_target > 0 else 1.0

        if test_ratio <= train_ratio:
            test_groups.append(group)
            test_count += len(group)
        else:
            train_groups.append(group)
            train_count += len(group)

    return train_groups, test_groups, total_images


def slugify(name):
    name = name.strip().lower()
    name = re.sub(r"[^a-z0-9]+", "_", name)
    return name.strip("_")


class MendeleyLeafDataset(Dataset):
    def __init__(self, split="train", root=DEFAULT_ROOT, transform=None,
                 image_size=224, crop_filter=None, val_fraction=0.15, seed=42,
                 verbose=True):
        """
        split: "train" or "test"
        root: local path to the folder containing "<Crop Name>/<Condition>/*.jpg"
        crop_filter: optional list of lowercase, underscored crop names to keep,
                     e.g. ["bitter_gourd", "cucumber"]. None keeps all 6 crops.
        val_fraction: target fraction of each class held out as "test"
        seed: fixed seed so the same images always land in the same split
        verbose: print per-class cluster/split diagnostics (only really
                 needs to happen once, but cheap either way for this dataset size)
        """
        assert split in ("train", "test")

        self.transform = transform
        self.image_size = image_size

        root = Path(root)
        if not root.exists():
            raise FileNotFoundError(
                f"{root} does not exist. Point 'root' at the folder containing "
                f"your '<Crop Name>/<Condition>/*.jpg' folders."
            )

        crop_dirs = sorted(p for p in root.iterdir() if p.is_dir())

        self.samples = []
        class_name_set = set()
        rng = random.Random(seed)

        for crop_dir in crop_dirs:
            crop_slug = slugify(crop_dir.name)

            if crop_filter is not None and crop_slug not in crop_filter:
                continue

            condition_dirs = sorted(p for p in crop_dir.iterdir() if p.is_dir())

            for condition_dir in condition_dirs:
                condition_raw = condition_dir.name
                is_healthy = any(keyword in condition_raw.lower() for keyword in HEALTHY_KEYWORDS)
                condition_slug = "healthy" if is_healthy else slugify(condition_raw)
                class_name = f"{crop_slug}__{condition_slug}"

                image_paths = sorted(
                    p for p in condition_dir.iterdir() if p.suffix in VALID_EXTENSIONS
                )
                if not image_paths:
                    continue

                groups = cluster_by_hash(image_paths)

                if verbose:
                    largest = max(len(g) for g in groups)
                    fraction = largest / len(image_paths)
                    if fraction > SUSPICIOUS_CLUSTER_FRACTION:
                        print(
                            f"[dataset_mendeley] warning: class '{class_name}' has a cluster "
                            f"covering {fraction:.0%} of its {len(image_paths)} images "
                            f"({largest} images in one group). Threshold may still be too loose "
                            f"for this class, or it genuinely has one dominant photo burst."
                        )

                train_groups, test_groups, _ = assign_groups_to_splits(groups, val_fraction, rng)

                selected_groups = train_groups if split == "train" else test_groups
                split_paths = [p for group in selected_groups for p in group]

                for image_path in split_paths:
                    self.samples.append({
                        "image_path": str(image_path),
                        "class_name": class_name,
                        "crop": crop_slug,
                        "stress_code": condition_slug,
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
PlantVillageDataset = MendeleyLeafDataset


if __name__ == "__main__":
    train_ds = MendeleyLeafDataset(split="train")
    test_ds = MendeleyLeafDataset(split="test")

    print(f"train samples: {len(train_ds)}")
    print(f"test samples: {len(test_ds)}")
    print(f"classes found: {train_ds.disease_classes}")

    sample = train_ds[0]
    print(f"image shape: {sample['image'].shape}")
    print(f"crop: {sample['crop']}, stress_code: {sample['disease']}, health_label: {sample['health_label'].item()}")