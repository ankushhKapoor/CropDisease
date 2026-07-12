"""
check_mendeley_leakage.py

Directly verifies dataset_mendeley.py's train/test split has no leakage,
rather than just trusting that the fixed clustering "should" have worked.

Checks two things:
1. Exact overlap: any image_path appearing in both splits (would mean a
   straight-up bug, e.g. a sample assigned to both).
2. Near-duplicate overlap: any train image whose hash is within the same
   duplicate threshold as a test image (would mean the clustering missed a
   duplicate pair and split it across train/test after all).
"""

import config
from dataset_mendeley import (
    MendeleyLeafDataset,
    average_hash,
    hamming_distance,
    DUPLICATE_HAMMING_THRESHOLD,
)


def main():
    crop_filter = getattr(config, "MENDELEY_CROP_FILTER", None)
    root = getattr(config, "MENDELEY_DATA_ROOT", None)

    kwargs = dict(crop_filter=crop_filter, verbose=False)
    if root is not None:
        kwargs["root"] = root

    train_ds = MendeleyLeafDataset(split="train", **kwargs)
    test_ds = MendeleyLeafDataset(split="test", **kwargs)

    train_paths = {s["image_path"] for s in train_ds.samples}
    test_paths = {s["image_path"] for s in test_ds.samples}

    exact_overlap = train_paths & test_paths
    print(f"train images: {len(train_paths)}")
    print(f"test images: {len(test_paths)}")
    print(f"exact path overlap: {len(exact_overlap)}")
    if exact_overlap:
        print("THIS IS A BUG if non-zero -- same file assigned to both splits:")
        for p in list(exact_overlap)[:10]:
            print(f"  {p}")
        return

    print(f"\nhashing {len(train_paths)} train images and {len(test_paths)} test images "
          f"to check for near-duplicates across the split (this takes a bit)...")

    train_hashes = {p: average_hash(p) for p in train_paths}
    test_hashes = {p: average_hash(p) for p in test_paths}

    near_duplicates = []
    for test_path, test_hash in test_hashes.items():
        for train_path, train_hash in train_hashes.items():
            dist = hamming_distance(test_hash, train_hash)
            if dist <= DUPLICATE_HAMMING_THRESHOLD:
                near_duplicates.append((test_path, train_path, dist))

    print(f"\nnear-duplicate pairs found across train/test: {len(near_duplicates)}")
    if near_duplicates:
        print("sample pairs (test_path, train_path, hamming_distance):")
        for test_path, train_path, dist in near_duplicates[:15]:
            print(f"  test: {test_path}")
            print(f"  train: {train_path}")
            print(f"  distance: {dist}\n")
    else:
        print("no near-duplicates found across the split, at the current threshold.")


if __name__ == "__main__":
    main()