"""
confusion_matrix.py

Runs a trained checkpoint on its dataset's held-out test split and prints a
full confusion matrix, plus per-class precision/recall/f1 -- so crop/disease
confusion patterns (e.g. bitter_gourd vs cucumber) show up precisely,
instead of being guessed at from a handful of manual inference examples.

Usage:
    uv run confusion_matrix.py --dataset disease --backbone efficientnet_b0
"""

import argparse
import importlib

import torch
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report

import config
from model import CropDiseaseModel
from transforms import build_transforms


DATASET_MODULES = {
    "disease": "dataset",
    "freshrotten": "dataset_freshrotten",
    "mendeley": "dataset_mendeley",
}

CROP_FILTERS = {
    "disease": getattr(config, "CROP_FILTER", None),
    "freshrotten": getattr(config, "FRESHROTTEN_CROP_FILTER", None),
    "mendeley": getattr(config, "MENDELEY_CROP_FILTER", None),
}

DATASET_ROOTS = {
    "disease": getattr(config, "DISEASE_DATA_ROOT", None),
    "mendeley": getattr(config, "MENDELEY_DATA_ROOT", None),
}


def build_dataset(dataset_name, split, transform, image_size, crop_filter):
    dataset_module = importlib.import_module(DATASET_MODULES[dataset_name])
    PlantVillageDataset = dataset_module.PlantVillageDataset

    kwargs = dict(split=split, transform=transform, image_size=image_size, crop_filter=crop_filter)
    root = DATASET_ROOTS.get(dataset_name)
    if root is not None:
        kwargs["root"] = root

    return PlantVillageDataset(**kwargs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, choices=list(DATASET_MODULES.keys()), default="disease")
    parser.add_argument("--backbone", type=str, default=config.BACKBONE)
    parser.add_argument("--frozen", action="store_true")
    parser.add_argument("--checkpoint", type=str, default=None,
                         help="overrides the default checkpoints/<dataset>/<backbone>[_frozen]/best.pt path")
    parser.add_argument("--image_size", type=int, default=config.IMAGE_SIZE)
    parser.add_argument("--batch_size", type=int, default=config.BATCH_SIZE)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.checkpoint:
        checkpoint_path = args.checkpoint
    else:
        run_name = args.backbone + ("_frozen" if args.frozen else "")
        checkpoint_path = str(config.CHECKPOINT_DIR / args.dataset / run_name / "best.pt")

    crop_filter = CROP_FILTERS[args.dataset]
    _, eval_tf = build_transforms(args.image_size)

    test_ds = build_dataset(args.dataset, "test", eval_tf, args.image_size, crop_filter)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    class_names = test_ds.disease_classes

    checkpoint = torch.load(checkpoint_path, map_location=device)
    backbone = checkpoint.get("backbone", args.backbone)
    num_disease_classes = checkpoint.get("num_disease_classes", len(class_names))

    model = CropDiseaseModel(backbone_name=backbone, pretrained=False, num_disease_classes=num_disease_classes)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    print(f"loaded {checkpoint_path} (backbone {backbone}, epoch {checkpoint['epoch']+1})")
    print(f"test samples: {len(test_ds)}, classes: {len(class_names)}\n")

    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in test_loader:
            images = batch["image"].to(device)
            labels = batch["disease_label"]

            outputs = model(images)
            preds = outputs["disease_logits"].argmax(dim=1).cpu()

            all_preds.append(preds)
            all_labels.append(labels)

    all_preds = torch.cat(all_preds).numpy()
    all_labels = torch.cat(all_labels).numpy()

    print("=== per-class precision / recall / f1 ===")
    print(classification_report(all_labels, all_preds, target_names=class_names, zero_division=0))

    print("=== confusion matrix (rows = true class, columns = predicted class) ===")
    cm = confusion_matrix(all_labels, all_preds, labels=range(len(class_names)))

    header = "true\\pred".ljust(22) + "".join(name[:8].rjust(9) for name in class_names)
    print(header)
    for i, row in enumerate(cm):
        row_str = class_names[i][:20].ljust(22) + "".join(str(v).rjust(9) for v in row)
        print(row_str)

    print("\n=== top confused pairs (true_class -> predicted_class: count), excluding diagonal ===")
    confusions = []
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if i != j and cm[i][j] > 0:
                confusions.append((cm[i][j], class_names[i], class_names[j]))
    confusions.sort(reverse=True)
    for count, true_name, pred_name in confusions[:15]:
        print(f"  {true_name} -> {pred_name}: {count}")


if __name__ == "__main__":
    main()