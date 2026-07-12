import os
import time
import argparse
import datetime
import importlib

import torch
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from sklearn.metrics import precision_recall_fscore_support

import config
from model import CropDiseaseModel, compute_multi_task_loss
from transforms import build_transforms


# Two datasets live in this project:
# - "disease" (dataset.py)            -> OLID I, leaf disease/pest/deficiency, priority model
# - "freshrotten" (dataset_freshrotten.py) -> Kaggle fresh/rotten produce, secondary model
DATASET_MODULES = {
    "disease": "dataset",
    "freshrotten": "dataset_freshrotten",
}

# Each dataset module normalizes crop names slightly differently
# (bellpepper vs capsicum, etc), so the crop filter is looked up per dataset.
CROP_FILTERS = {
    "disease": getattr(config, "CROP_FILTER", None),
    "freshrotten": getattr(config, "FRESHROTTEN_CROP_FILTER", None),
}


def format_seconds(seconds):
    return str(datetime.timedelta(seconds=int(seconds)))


def run_epoch(model, loader, optimizer, scaler, device, epoch, epochs, train=True,
              health_weight=1.0, disease_weight=1.0, consistency_weight=0.0,
              healthy_disease_idx=None, desc_phase=None):
    model.train() if train else model.eval()

    total_loss = 0.0
    total_health_correct = 0
    total_disease_correct = 0
    total_samples = 0

    all_health_preds = []
    all_health_labels = []
    all_disease_preds = []
    all_disease_labels = []

    context = torch.enable_grad() if train else torch.no_grad()
    phase = desc_phase or ("train" if train else "val")

    progress = tqdm(loader, desc=f"epoch {epoch+1}/{epochs} [{phase}]", leave=False)

    with context:
        for batch in progress:
            images = batch["image"].to(device, non_blocking=True)
            batch["health_label"] = batch["health_label"].to(device, non_blocking=True)
            batch["disease_label"] = batch["disease_label"].to(device, non_blocking=True)

            if train:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=scaler is not None):
                outputs = model(images)
                loss, loss_breakdown = compute_multi_task_loss(
                    outputs, batch,
                    health_weight=health_weight,
                    disease_weight=disease_weight,
                    consistency_weight=consistency_weight,
                    healthy_disease_idx=healthy_disease_idx,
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

            health_preds = outputs["health_logits"].argmax(dim=1)
            disease_preds = outputs["disease_logits"].argmax(dim=1)

            health_correct = (health_preds == batch["health_label"]).sum().item()
            disease_correct = (disease_preds == batch["disease_label"]).sum().item()
            total_health_correct += health_correct
            total_disease_correct += disease_correct

            all_health_preds.append(health_preds.detach().cpu())
            all_health_labels.append(batch["health_label"].detach().cpu())
            all_disease_preds.append(disease_preds.detach().cpu())
            all_disease_labels.append(batch["disease_label"].detach().cpu())

            progress.set_postfix(
                loss=f"{total_loss / total_samples:.4f}",
                health_acc=f"{total_health_correct / total_samples:.4f}",
                disease_acc=f"{total_disease_correct / total_samples:.4f}",
            )

    avg_loss = total_loss / total_samples
    health_acc = total_health_correct / total_samples
    disease_acc = total_disease_correct / total_samples

    all_health_preds = torch.cat(all_health_preds).numpy()
    all_health_labels = torch.cat(all_health_labels).numpy()
    all_disease_preds = torch.cat(all_disease_preds).numpy()
    all_disease_labels = torch.cat(all_disease_labels).numpy()

    health_precision, health_recall, health_f1, _ = precision_recall_fscore_support(
        all_health_labels, all_health_preds, average="macro", zero_division=0,
    )
    disease_precision, disease_recall, disease_f1, _ = precision_recall_fscore_support(
        all_disease_labels, all_disease_preds, average="macro", zero_division=0,
    )

    metrics = {
        "loss": avg_loss,
        "health_acc": health_acc,
        "disease_acc": disease_acc,
        "health_precision": health_precision,
        "health_recall": health_recall,
        "health_f1": health_f1,
        "disease_precision": disease_precision,
        "disease_recall": disease_recall,
        "disease_f1": disease_f1,
    }

    return metrics


def save_checkpoint(model, optimizer, epoch, best_metric, path, backbone_name, num_disease_classes):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_metric": best_metric,
        "backbone": backbone_name,
        "num_disease_classes": num_disease_classes,
    }, path)


def print_metrics_line(prefix, metrics):
    print(
        f"{prefix}_loss {metrics['loss']:.4f} "
        f"{prefix}_health_acc {metrics['health_acc']:.4f} {prefix}_disease_acc {metrics['disease_acc']:.4f} "
        f"{prefix}_health_precision {metrics['health_precision']:.4f} {prefix}_health_recall {metrics['health_recall']:.4f} {prefix}_health_f1 {metrics['health_f1']:.4f} "
        f"{prefix}_disease_precision {metrics['disease_precision']:.4f} {prefix}_disease_recall {metrics['disease_recall']:.4f} {prefix}_disease_f1 {metrics['disease_f1']:.4f}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, choices=list(DATASET_MODULES.keys()), default="disease",
                         help="which dataset/model to train: 'disease' (OLID, priority) or 'freshrotten' (Kaggle fresh/rotten, secondary)")
    parser.add_argument("--backbone", type=str, default=config.BACKBONE)
    parser.add_argument("--image_size", type=int, default=config.IMAGE_SIZE)
    parser.add_argument("--batch_size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--lr", type=float, default=config.LR)
    parser.add_argument("--backbone_lr_mult", type=float, default=getattr(config, "BACKBONE_LR_MULT", 1.0),
                         help="pretrained backbone trains at lr * this value, heads train at full lr")
    parser.add_argument("--warmup_epochs", type=int, default=getattr(config, "WARMUP_EPOCHS", 0),
                         help="epochs of linear LR warmup before the cosine schedule starts")
    parser.add_argument("--weight_decay", type=float, default=config.WEIGHT_DECAY)
    parser.add_argument("--num_workers", type=int, default=config.NUM_WORKERS)
    parser.add_argument("--health_weight", type=float, default=config.HEALTH_WEIGHT)
    parser.add_argument("--disease_weight", type=float, default=config.DISEASE_WEIGHT)
    parser.add_argument("--consistency_weight", type=float, default=getattr(config, "CONSISTENCY_WEIGHT", 0.3),
                         help="weight on the loss term that penalizes health/disease head disagreement, 0 disables it")
    parser.add_argument("--no_amp", action="store_true", default=not config.USE_AMP)
    parser.add_argument("--resume", type=str, default=config.RESUME_FROM)
    parser.add_argument("--log_dir", type=str, default=None,
                         help="defaults to runs/<dataset>/<backbone> if not set")
    parser.add_argument("--clear_logs", action="store_true",
                         help="delete existing TensorBoard logs for this dataset+backbone before starting")
    parser.add_argument("--val_fraction", type=float, default=0.1,
                         help="fraction of the train split carved out as validation, held-out test split is never touched until training finishes")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip_val", action="store_true",
                         help="train on 100%% of the train split with no per-epoch validation, only print train metrics, evaluate on test once at the end")
    args = parser.parse_args()

    dataset_module = importlib.import_module(DATASET_MODULES[args.dataset])
    PlantVillageDataset = dataset_module.PlantVillageDataset
    crop_filter = CROP_FILTERS[args.dataset]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        print(f"device: cuda ({torch.cuda.get_device_name(device)})")
    else:
        print("device: cpu")

    print(f"dataset: {args.dataset} ({DATASET_MODULES[args.dataset]}.py), crop_filter: {crop_filter}")

    log_dir = args.log_dir or str(config.PROJECT_ROOT / "runs" / args.dataset / args.backbone)
    checkpoint_dir = config.CHECKPOINT_DIR / args.dataset / args.backbone

    if args.clear_logs:
        import shutil
        shutil.rmtree(log_dir, ignore_errors=True)

    train_tf, eval_tf = build_transforms(args.image_size)

    # full_train_ds is split further into train/val below (unless --skip_val).
    # the held-out test split is loaded but never used inside the epoch loop.
    full_train_ds = PlantVillageDataset(
        split="train", transform=train_tf, image_size=args.image_size, crop_filter=crop_filter,
    )
    test_ds = PlantVillageDataset(
        split="test", transform=eval_tf, image_size=args.image_size, crop_filter=crop_filter,
    )

    if args.skip_val:
        train_loader = DataLoader(
            full_train_ds, batch_size=args.batch_size, shuffle=True,
            num_workers=args.num_workers, pin_memory=True, drop_last=True,
        )
        val_loader = None
        print(f"train samples: {len(full_train_ds)} (no val split, skip_val is on), test samples (untouched): {len(test_ds)}")
    else:
        val_size = int(len(full_train_ds) * args.val_fraction)
        train_size = len(full_train_ds) - val_size
        generator = torch.Generator().manual_seed(args.seed)
        train_subset, val_subset = random_split(full_train_ds, [train_size, val_size], generator=generator)

        # val subset must use eval-time transforms, not the train-time augmentations,
        # so wrap it with a lightweight view that swaps the transform on the underlying dataset.
        val_ds_eval = PlantVillageDataset(
            split="train", transform=eval_tf, image_size=args.image_size, crop_filter=crop_filter,
        )
        val_subset_eval = torch.utils.data.Subset(val_ds_eval, val_subset.indices)

        train_loader = DataLoader(
            train_subset, batch_size=args.batch_size, shuffle=True,
            num_workers=args.num_workers, pin_memory=True, drop_last=True,
        )
        val_loader = DataLoader(
            val_subset_eval, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=True,
        )
        print(f"train samples: {len(train_subset)}, val samples: {len(val_subset)}, test samples (untouched): {len(test_ds)}")

    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    num_disease_classes = len(full_train_ds.disease_to_idx)

    healthy_disease_idx = torch.tensor(
        [idx for name, idx in full_train_ds.disease_to_idx.items() if name.endswith("__healthy")],
        dtype=torch.long, device=device,
    )

    model = CropDiseaseModel(
        backbone_name=args.backbone,
        pretrained=True,
        num_disease_classes=num_disease_classes,
    )
    model.to(device)

    head_params = list(model.health_head.parameters()) + list(model.disease_head.parameters())
    if model.severity_head is not None:
        head_params += list(model.severity_head.parameters())

    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": args.lr * args.backbone_lr_mult},
            {"params": head_params, "lr": args.lr},
        ],
        weight_decay=args.weight_decay,
    )

    if args.warmup_epochs > 0:
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, total_iters=args.warmup_epochs,
        )
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(args.epochs - args.warmup_epochs, 1),
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup, cosine], milestones=[args.warmup_epochs],
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    use_amp = (not args.no_amp) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    start_epoch = 0
    best_metric = 0.0

    if args.resume and os.path.exists(args.resume):
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        best_metric = checkpoint.get("best_metric", checkpoint.get("best_acc", 0.0))

    writer = SummaryWriter(log_dir=log_dir)

    epoch_times = []

    for epoch in range(start_epoch, args.epochs):
        start_time = time.time()

        train_metrics = run_epoch(
            model, train_loader, optimizer, scaler, device, epoch, args.epochs, train=True,
            health_weight=args.health_weight, disease_weight=args.disease_weight,
            consistency_weight=args.consistency_weight, healthy_disease_idx=healthy_disease_idx,
        )

        if val_loader is not None:
            val_metrics = run_epoch(
                model, val_loader, optimizer, scaler, device, epoch, args.epochs, train=False,
                health_weight=args.health_weight, disease_weight=args.disease_weight,
                consistency_weight=args.consistency_weight, healthy_disease_idx=healthy_disease_idx,
            )
        else:
            val_metrics = None

        scheduler.step()
        elapsed = time.time() - start_time
        epoch_times.append(elapsed)

        avg_epoch_time = sum(epoch_times) / len(epoch_times)
        remaining_epochs = args.epochs - (epoch + 1)
        eta_seconds = avg_epoch_time * remaining_epochs

        print(f"epoch {epoch+1}/{args.epochs}")
        print_metrics_line("train", train_metrics)
        if val_metrics is not None:
            print_metrics_line("val", val_metrics)
        print(f"time {elapsed:.1f}s eta {format_seconds(eta_seconds)}")

        writer.add_scalar("loss/train", train_metrics["loss"], epoch)
        writer.add_scalar("health_acc/train", train_metrics["health_acc"], epoch)
        writer.add_scalar("disease_acc/train", train_metrics["disease_acc"], epoch)
        writer.add_scalar("health_precision/train", train_metrics["health_precision"], epoch)
        writer.add_scalar("health_recall/train", train_metrics["health_recall"], epoch)
        writer.add_scalar("health_f1/train", train_metrics["health_f1"], epoch)
        writer.add_scalar("disease_precision/train", train_metrics["disease_precision"], epoch)
        writer.add_scalar("disease_recall/train", train_metrics["disease_recall"], epoch)
        writer.add_scalar("disease_f1/train", train_metrics["disease_f1"], epoch)

        if val_metrics is not None:
            writer.add_scalar("loss/val", val_metrics["loss"], epoch)
            writer.add_scalar("health_acc/val", val_metrics["health_acc"], epoch)
            writer.add_scalar("disease_acc/val", val_metrics["disease_acc"], epoch)
            writer.add_scalar("health_precision/val", val_metrics["health_precision"], epoch)
            writer.add_scalar("health_recall/val", val_metrics["health_recall"], epoch)
            writer.add_scalar("health_f1/val", val_metrics["health_f1"], epoch)
            writer.add_scalar("disease_precision/val", val_metrics["disease_precision"], epoch)
            writer.add_scalar("disease_recall/val", val_metrics["disease_recall"], epoch)
            writer.add_scalar("disease_f1/val", val_metrics["disease_f1"], epoch)

        writer.add_scalar("lr/backbone", scheduler.get_last_lr()[0], epoch)
        writer.add_scalar("lr/head", scheduler.get_last_lr()[1], epoch)
        writer.flush()

        save_checkpoint(model, optimizer, epoch, best_metric, checkpoint_dir / "last.pt",
                         args.backbone, num_disease_classes)
        save_checkpoint(model, optimizer, epoch, best_metric, checkpoint_dir / f"epoch_{epoch+1}.pt",
                         args.backbone, num_disease_classes)

        # Checkpoint selection uses macro disease_f1 (not accuracy), since disease
        # classes are imbalanced and f1 is the metric actually reported/cared about.
        # ">=" so the checkpoint keeps advancing to the latest epoch on a plateau,
        # instead of freezing on whichever epoch first hit the peak.
        checkpoint_metric = val_metrics["disease_f1"] if val_metrics is not None else train_metrics["disease_f1"]
        if checkpoint_metric >= best_metric:
            best_metric = checkpoint_metric
            save_checkpoint(model, optimizer, epoch, best_metric, checkpoint_dir / "best.pt",
                             args.backbone, num_disease_classes)

    writer.close()

    print("\ntraining finished, running final evaluation on held-out test split (touched only now, for the first time)")

    best_checkpoint_path = checkpoint_dir / "best.pt"
    if best_checkpoint_path.exists():
        checkpoint = torch.load(best_checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"loaded best.pt: epoch {checkpoint['epoch']+1}, best_metric {checkpoint['best_metric']:.4f}")

    test_metrics = run_epoch(
        model, test_loader, optimizer, scaler, device, args.epochs - 1, args.epochs, train=False,
        health_weight=args.health_weight, disease_weight=args.disease_weight,
        consistency_weight=args.consistency_weight, healthy_disease_idx=healthy_disease_idx,
        desc_phase="final_test",
    )

    print_metrics_line("test", test_metrics)


if __name__ == "__main__":
    main()