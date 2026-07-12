"""
inference.py

Run one or more trained CropDiseaseModel checkpoints on an image or folder
of images. Pass multiple --checkpoint paths (space separated) to ensemble
across them -- softmax outputs are averaged before taking the final
prediction. Checkpoints can be different backbones (e.g. one
efficientnet_b0 run and one resnet50 run trained separately); each
checkpoint stores its own backbone name and disease class count so they
don't need to be specified manually.

Class mapping (disease_to_idx) is derived dynamically the same way train.py
does it -- by instantiating the train split of the dataset with the same
crop_filter (and root, now that it's wired through -- see DATASET_ROOTS)
used during training, so the index-to-class mapping always matches what
the checkpoints were trained on. This requires the local data folder for
whichever --dataset you pass to be present, same as training.

Note: "mendeley" is included here for completeness (e.g. sanity-checking a
mendeley-trained checkpoint directly) but it's meant as a pretraining
source, not a deployment target -- the checkpoint you actually want to run
on real photos is the one from --dataset disease, optionally initialized
from a mendeley backbone via train.py's --init_backbone_from.

Usage:
    uv run inference.py --input path/to/leaf.jpg
    uv run inference.py --input path/to/folder --topk 3
    uv run inference.py --input leaf.jpg --checkpoint checkpoints/disease/efficientnet_b0/best.pt checkpoints/disease/resnet50/best.pt
    uv run inference.py --input leaf.jpg --dataset disease --backbone efficientnet_b0 --frozen
"""

import argparse
import importlib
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
    "mendeley": "dataset_mendeley",
}

CROP_FILTERS = {
    "disease": getattr(config, "CROP_FILTER", None),
    "freshrotten": getattr(config, "FRESHROTTEN_CROP_FILTER", None),
    "mendeley": getattr(config, "MENDELEY_CROP_FILTER", None),
}

# Mirrors train.py's DATASET_ROOTS: wires config's *_DATA_ROOT values through
# so the class mapping is built from the same folder training actually used,
# instead of silently falling back to each dataset module's own DEFAULT_ROOT.
# freshrotten manages its own root via kagglehub / local_root / output_dir
# and is intentionally left out here.
DATASET_ROOTS = {
    "disease": getattr(config, "DISEASE_DATA_ROOT", None),
    "mendeley": getattr(config, "MENDELEY_DATA_ROOT", None),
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
    dataset_module = importlib.import_module(DATASET_MODULES[dataset_name])
    PlantVillageDataset = dataset_module.PlantVillageDataset

    kwargs = dict(split="train", transform=None, image_size=image_size, crop_filter=crop_filter)

    root = DATASET_ROOTS.get(dataset_name)
    if root is not None:
        kwargs["root"] = root

    train_ds = PlantVillageDataset(**kwargs)
    idx_to_disease = {idx: name for name, idx in train_ds.disease_to_idx.items()}
    return idx_to_disease


def load_model(checkpoint_path, device, fallback_backbone, fallback_num_disease_classes):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    backbone = checkpoint.get("backbone", fallback_backbone)
    num_disease_classes = checkpoint.get("num_disease_classes", fallback_num_disease_classes)

    model = CropDiseaseModel(
        backbone_name=backbone,
        pretrained=False,
        num_disease_classes=num_disease_classes,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint, backbone


@torch.no_grad()
def predict(models, image_tensor, idx_to_disease, topk, device):
    image_tensor = image_tensor.unsqueeze(0).to(device)

    health_probs_sum = None
    disease_probs_sum = None

    for model in models:
        outputs = model(image_tensor)
        health_probs = F.softmax(outputs["health_logits"], dim=1)
        disease_probs = F.softmax(outputs["disease_logits"], dim=1)

        health_probs_sum = health_probs if health_probs_sum is None else health_probs_sum + health_probs
        disease_probs_sum = disease_probs if disease_probs_sum is None else disease_probs_sum + disease_probs

    health_probs = (health_probs_sum / len(models)).squeeze(0).cpu()
    disease_probs = (disease_probs_sum / len(models)).squeeze(0).cpu()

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
    parser.add_argument("--checkpoint", type=str, nargs="+", default=None,
                         help="one or more checkpoint paths, space separated, ensembled by averaging "
                              "softmax outputs. Defaults to checkpoints/<dataset>/<backbone>[_frozen]/best.pt")
    parser.add_argument("--backbone", type=str, default=config.BACKBONE,
                         help="only used to build the default checkpoint path when --checkpoint is not given")
    parser.add_argument("--frozen", action="store_true",
                         help="look up checkpoints/<dataset>/<backbone>_frozen/best.pt instead, "
                              "matching train.py's --freeze_backbone run naming. Only affects the "
                              "default checkpoint path, ignored if --checkpoint is given explicitly.")
    parser.add_argument("--image_size", type=int, default=config.IMAGE_SIZE)
    parser.add_argument("--topk", type=int, default=1,
                         help="number of top disease predictions to show per image")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.checkpoint:
        checkpoint_paths = args.checkpoint
    else:
        run_name = args.backbone + ("_frozen" if args.frozen else "")
        checkpoint_paths = [str(config.CHECKPOINT_DIR / args.dataset / run_name / "best.pt")]

    for path in checkpoint_paths:
        if not Path(path).exists():
            raise FileNotFoundError(f"checkpoint not found: {path}")

    crop_filter = CROP_FILTERS[args.dataset]
    idx_to_disease = build_class_mapping(args.dataset, crop_filter, args.image_size)
    num_disease_classes = len(idx_to_disease)

    models = []
    for path in checkpoint_paths:
        model, checkpoint, backbone = load_model(path, device, args.backbone, num_disease_classes)
        models.append(model)
        print(f"loaded checkpoint: {path} (backbone {backbone}, epoch {checkpoint['epoch']+1})")

    transform = get_inference_transform(args.image_size)
    image_paths = collect_image_paths(args.input)

    for image_path in image_paths:
        img = Image.open(image_path).convert("RGB")
        image_tensor = transform(img)

        result = predict(models, image_tensor, idx_to_disease, args.topk, device)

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