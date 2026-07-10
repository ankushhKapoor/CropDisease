import os
import time
import argparse

import torch
from torch.utils.data import DataLoader

import config
from dataset import PlantVillageDataset
from model import CropDiseaseModel, compute_multi_task_loss
from transforms import build_transforms


def compute_accuracy(logits, labels):
    preds = logits.argmax(dim=1)
    correct = (preds == labels).sum().item()
    return correct, labels.size(0)


def run_epoch(model, loader, optimizer, scaler, device, train=True,
              health_weight=1.0, disease_weight=1.0):
    model.train() if train else model.eval()

    total_loss = 0.0
    total_health_correct = 0
    total_disease_correct = 0
    total_samples = 0

    context = torch.enable_grad() if train else torch.no_grad()

    with context:
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            batch["health_label"] = batch["health_label"].to(device, non_blocking=True)
            batch["disease_label"] = batch["disease_label"].to(device, non_blocking=True)

            if train:
                optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=scaler is not None):
                outputs = model(images)
                loss, loss_breakdown = compute_multi_task_loss(
                    outputs, batch,
                    health_weight=health_weight,
                    disease_weight=disease_weight,
                )

            if train:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            health_correct, _ = compute_accuracy(outputs["health_logits"], batch["health_label"])
            disease_correct, _ = compute_accuracy(outputs["disease_logits"], batch["disease_label"])
            total_health_correct += health_correct
            total_disease_correct += disease_correct

    avg_loss = total_loss / total_samples
    health_acc = total_health_correct / total_samples
    disease_acc = total_disease_correct / total_samples

    return avg_loss, health_acc, disease_acc


def save_checkpoint(model, optimizer, epoch, best_acc, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_acc": best_acc,
    }, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_name", type=str, default=config.CONFIG_NAME)
    parser.add_argument("--backbone", type=str, default=config.BACKBONE)
    parser.add_argument("--image_size", type=int, default=config.IMAGE_SIZE)
    parser.add_argument("--batch_size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--lr", type=float, default=config.LR)
    parser.add_argument("--weight_decay", type=float, default=config.WEIGHT_DECAY)
    parser.add_argument("--num_workers", type=int, default=config.NUM_WORKERS)
    parser.add_argument("--health_weight", type=float, default=config.HEALTH_WEIGHT)
    parser.add_argument("--disease_weight", type=float, default=config.DISEASE_WEIGHT)
    parser.add_argument("--no_amp", action="store_true", default=not config.USE_AMP)
    parser.add_argument("--resume", type=str, default=config.RESUME_FROM)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_tf, eval_tf = build_transforms(args.image_size)

    train_ds = PlantVillageDataset(
        split="train", config_name=args.config_name,
        transform=train_tf, image_size=args.image_size,
    )
    test_ds = PlantVillageDataset(
        split="test", config_name=args.config_name,
        transform=eval_tf, image_size=args.image_size,
    )

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    num_disease_classes = len(train_ds.disease_to_idx)

    model = CropDiseaseModel(
        backbone_name=args.backbone,
        pretrained=True,
        num_disease_classes=num_disease_classes,
    )
    model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    use_amp = (not args.no_amp) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp) if use_amp else None

    start_epoch = 0
    best_acc = 0.0

    if args.resume and os.path.exists(args.resume):
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        best_acc = checkpoint["best_acc"]

    for epoch in range(start_epoch, args.epochs):
        start_time = time.time()

        train_loss, train_health_acc, train_disease_acc = run_epoch(
            model, train_loader, optimizer, scaler, device, train=True,
            health_weight=args.health_weight, disease_weight=args.disease_weight,
        )

        val_loss, val_health_acc, val_disease_acc = run_epoch(
            model, test_loader, optimizer, scaler, device, train=False,
            health_weight=args.health_weight, disease_weight=args.disease_weight,
        )

        scheduler.step()
        elapsed = time.time() - start_time

        print(
            f"epoch {epoch+1}/{args.epochs} "
            f"train_loss {train_loss:.4f} train_health_acc {train_health_acc:.4f} train_disease_acc {train_disease_acc:.4f} "
            f"val_loss {val_loss:.4f} val_health_acc {val_health_acc:.4f} val_disease_acc {val_disease_acc:.4f} "
            f"time {elapsed:.1f}s"
        )

        save_checkpoint(model, optimizer, epoch, best_acc, config.CHECKPOINT_DIR / "last.pt")

        if val_disease_acc > best_acc:
            best_acc = val_disease_acc
            save_checkpoint(model, optimizer, epoch, best_acc, config.CHECKPOINT_DIR / "best.pt")


if __name__ == "__main__":
    main()