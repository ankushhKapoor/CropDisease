import argparse

import torch
from PIL import Image

import config
from dataset import PlantVillageDataset, parse_label
from model import CropDiseaseModel
from transforms import get_inference_transform


def load_class_names(config_name, image_size):
    """
    We need the same disease_to_idx mapping the model was trained with.
    Rebuilding it from the train split (without downloading images again,
    huggingface_hub caches files locally after the first run).
    """
    train_ds = PlantVillageDataset(split="train", config_name=config_name, image_size=image_size)
    idx_to_class = {idx: name for name, idx in train_ds.disease_to_idx.items()}
    return idx_to_class


def predict(image_path, checkpoint_path, config_name=config.CONFIG_NAME,
            image_size=config.IMAGE_SIZE, backbone=config.BACKBONE, top_k=3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    idx_to_class = load_class_names(config_name, image_size)
    num_disease_classes = len(idx_to_class)

    model = CropDiseaseModel(
        backbone_name=backbone,
        pretrained=False,
        num_disease_classes=num_disease_classes,
    )
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    transform = get_inference_transform(image_size)

    img = Image.open(image_path).convert("RGB")
    img_tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img_tensor)

    health_probs = torch.softmax(outputs["health_logits"], dim=1)[0]
    disease_probs = torch.softmax(outputs["disease_logits"], dim=1)[0]

    health_pred = health_probs.argmax().item()
    health_conf = health_probs[health_pred].item()

    top_k = min(top_k, disease_probs.size(0))
    top_probs, top_idxs = torch.topk(disease_probs, top_k)

    result = {
        "health_label": "healthy" if health_pred == 0 else "diseased",
        "health_confidence": health_conf,
        "top_predictions": [],
    }

    for prob, idx in zip(top_probs.tolist(), top_idxs.tolist()):
        class_name = idx_to_class[idx]
        crop, disease, is_healthy, severity = parse_label(class_name)
        result["top_predictions"].append({
            "class_name": class_name,
            "crop": crop,
            "disease": disease,
            "confidence": prob,
        })

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image_path", type=str)
    parser.add_argument("--checkpoint", type=str, default=str(config.CHECKPOINT_DIR / "best.pt"))
    parser.add_argument("--config_name", type=str, default=config.CONFIG_NAME)
    parser.add_argument("--image_size", type=int, default=config.IMAGE_SIZE)
    parser.add_argument("--backbone", type=str, default=config.BACKBONE)
    parser.add_argument("--top_k", type=int, default=3)
    args = parser.parse_args()

    result = predict(
        args.image_path, args.checkpoint,
        config_name=args.config_name, image_size=args.image_size,
        backbone=args.backbone, top_k=args.top_k,
    )

    print(f"image: {args.image_path}")
    print(f"health: {result['health_label']} (confidence {result['health_confidence']:.4f})")
    print("top predictions:")
    for pred in result["top_predictions"]:
        print(f"  {pred['crop']} - {pred['disease']}: {pred['confidence']:.4f}")


if __name__ == "__main__":
    main()