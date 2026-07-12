"""
inference.py

Run a trained CropDiseaseModel checkpoint on one image or a folder of images.

Class mapping (disease_to_idx) is derived dynamically the same way train.py
does it -- by instantiating the train split of the dataset with the same
crop_filter used during training, so the index-to-class mapping always
matches what the checkpoint was trained on. This does require the local
OLID data folder to be present (same as training), since that's where the
class folder names come from.

Usage:
    uv run inference.py --input path/to/leaf.jpg
    uv run inference.py --input path/to/folder --topk 3
    uv run inference.py --input leaf.jpg --checkpoint checkpoints/disease/last.pt
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

import config
from model import CropDiseaseModel
from transforms import get_inference_transform


DATASET_MODULES = {
    "disease": "dataset",
    "freshrotten": "dataset_freshrotten",
}

CROP_FILTERS = {
    "disease": getattr(config, "CROP_FILTER", None),
    "freshrotten": getattr(config, "FRESHROTTEN_CROP_FILTER", None),
}

VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")

HEALTH_LABELS = {0: "healthy", 1: "diseased"}


def collect_image_paths(input_path):
    input_path = Path(input_path)
    if input_path.is_dir():
        paths = sorted(p for p in input_path.iterdir() if p.suffix in VALID_EXTENSIONS)
        if not paths:
            raise FileNotFoundError(f"no images found in {input_path}")
        return paths
    if input_path.is_file():
        return [input_path]
    raise FileNotFoundError(f"{input_path} does not exist")


def build_class_mapping(dataset_name, crop_filter, image_size):
    import importlib

    dataset_module = importlib.import_module(DATASET_MODULES[dataset_name])
    PlantVillageDataset = dataset_module.PlantVillageDataset

    train_ds = PlantVillageDataset(
        split="train", transform=None, image_size=image_size, crop_filter=crop_filter,
    )
    idx_to_disease = {idx: name for name, idx in train_ds.disease_to_idx.items()}
    return idx_to_disease


def load_model(checkpoint_path, backbone, num_disease_classes, device):
    model = CropDiseaseModel(
        backbone_name=backbone,
        pretrained=False,
        num_disease_classes=num_disease_classes,
    )
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint


@torch.no_grad()
def predict(model, image_tensor, idx_to_disease, topk, device):
    image_tensor = image_tensor.unsqueeze(0).to(device)
    outputs = model(image_tensor)

    health_probs = F.softmax(outputs["health_logits"], dim=1).squeeze(0).cpu()
    disease_probs = F.softmax(outputs["disease_logits"], dim=1).squeeze(0).cpu()

    health_idx = int(health_probs.argmax())
    health_conf = float(health_probs[health_idx])

    topk = min(topk, disease_probs.numel())
    top_conf, top_idx = disease_probs.topk(topk)

    disease_predictions = [
        (idx_to_disease[int(idx)], float(conf))
        for conf, idx in zip(top_conf.tolist(), top_idx.tolist())
    ]

    top_disease_name = disease_predictions[0][0]
    top_disease_is_healthy = top_disease_name.endswith("__healthy")
    health_says_healthy = health_idx == 0
    heads_agree = top_disease_is_healthy == health_says_healthy

    return {
        "health_label": HEALTH_LABELS[health_idx],
        "health_confidence": health_conf,
        "disease_predictions": disease_predictions,
        "heads_agree": heads_agree,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True,
                         help="path to a single image or a folder of images")
    parser.add_argument("--dataset", type=str, choices=list(DATASET_MODULES.keys()), default="disease")
    parser.add_argument("--checkpoint", type=str, default=None,
                         help="defaults to checkpoints/<dataset>/best.pt")
    parser.add_argument("--backbone", type=str, default=config.BACKBONE)
    parser.add_argument("--image_size", type=int, default=config.IMAGE_SIZE)
    parser.add_argument("--topk", type=int, default=1,
                         help="number of top disease predictions to show per image")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint_path = args.checkpoint or str(config.CHECKPOINT_DIR / args.dataset / "best.pt")
    if not Path(checkpoint_path).exists():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")

    crop_filter = CROP_FILTERS[args.dataset]
    idx_to_disease = build_class_mapping(args.dataset, crop_filter, args.image_size)
    num_disease_classes = len(idx_to_disease)

    model, checkpoint = load_model(checkpoint_path, args.backbone, num_disease_classes, device)
    print(f"loaded checkpoint: {checkpoint_path} (epoch {checkpoint['epoch']+1})")

    transform = get_inference_transform(args.image_size)
    image_paths = collect_image_paths(args.input)

    for image_path in image_paths:
        img = Image.open(image_path).convert("RGB")
        image_tensor = transform(img)

        result = predict(model, image_tensor, idx_to_disease, args.topk, device)

        disease_str = ", ".join(
            f"{name} ({conf:.3f})" for name, conf in result["disease_predictions"]
        )
        flag = "" if result["heads_agree"] else "  [heads disagree]"
        print(
            f"{image_path.name}: health={result['health_label']} ({result['health_confidence']:.3f}) "
            f"disease={disease_str}{flag}"
        )


if __name__ == "__main__":
    main()