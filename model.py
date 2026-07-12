"""
model.py

Multi-head crop disease/condition classification model.

Architecture:
    Pretrained CNN backbone (config parameter)
            |
      shared feature vector
            |
      ------+------
      |            |
  health head   disease head
  (2 classes)   (N classes, set dynamically per dataset)

backbone_name selects which pretrained CNN to use. Available options:
    efficientnet_b0   - default, fits comfortably on 6GB VRAM
    efficientnet_v2_s - larger, more capacity
    resnet50          - different architecture family, useful for ensembling
    convnext_tiny     - different architecture family, useful for ensembling

Training several of these (different backbone_name per run, same dataset)
and averaging their softmax outputs at inference time (see inference.py)
tends to reduce variance and catch cases where one architecture's specific
biases lead it astray -- particularly useful here given how small OLID is.

NUM_DISEASE_CLASSES below is just a fallback default for standalone testing
(`uv run model.py`). In practice train.py always overrides this with
len(dataset.disease_to_idx), since the actual class count depends on which
dataset is active:
    - dataset.py (OLID, priority disease model): 11 classes
      (bitter_gourd: DM, healthy, JAS, K, K_Mg, LS, N_K -- 7 classes
       cucumber: healthy, K, N, N_K -- 4 classes)
    - dataset_freshrotten.py (fresh/rotten, secondary): 6 classes
      (fresh/rotten x bellpepper/bitter_gourd/cucumber)
    - dataset_mendeley.py (pretraining source): 6 crops x their own
      condition sets

Designed for 6GB VRAM: EfficientNet-B0 is the default since it comfortably
fits larger batch sizes at 224x224 on limited memory. Mixed precision
(torch.amp) is used during training via train.py to save memory further.
resnet50 and convnext_tiny are heavier; drop batch_size if you hit OOM.

CLASS WEIGHTING: OLID (and to a lesser extent Mendeley) has real class
imbalance -- each crop has one "healthy" folder but several disease/pest/
deficiency folders, so healthy images are a minority of the training set.
Plain cross-entropy then learns to favor predicting *some* disease over
healthy, since that's the statistically safer bet during training. This
showed up concretely: a model fine-tuned on OLID flagged every genuinely
healthy test photo as diseased. compute_multi_task_loss now accepts
health_class_weights / disease_class_weights (per-class inverse-frequency
tensors, see train.py's compute_class_weights) to directly counter this --
passing None for either just falls back to unweighted cross-entropy, so
nothing breaks for datasets/runs that don't need it.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


BACKBONE_NAME = "efficientnet_b0"
BACKBONE_CHOICES = ("efficientnet_b0", "efficientnet_v2_s", "resnet50", "convnext_tiny")

# Number of output classes for each head. NUM_DISEASE_CLASSES here is only
# a fallback for standalone testing -- train.py always passes the real,
# dataset-derived count.
NUM_HEALTH_CLASSES = 2
NUM_DISEASE_CLASSES = 11
NUM_SEVERITY_CLASSES = 2  # placeholder: "none" and "unknown" for now


def _build_backbone(backbone_name, pretrained=True):
    """
    Build a torchvision backbone and strip its classifier head, returning
    the backbone module and the size of its output feature vector.
    """
    weights_arg = "DEFAULT" if pretrained else None

    if backbone_name == "efficientnet_b0":
        net = models.efficientnet_b0(weights=weights_arg)
        feature_dim = net.classifier[1].in_features
        net.classifier = nn.Identity()
    elif backbone_name == "efficientnet_v2_s":
        net = models.efficientnet_v2_s(weights=weights_arg)
        feature_dim = net.classifier[1].in_features
        net.classifier = nn.Identity()
    elif backbone_name == "resnet50":
        net = models.resnet50(weights=weights_arg)
        feature_dim = net.fc.in_features
        net.fc = nn.Identity()
    elif backbone_name == "convnext_tiny":
        net = models.convnext_tiny(weights=weights_arg)
        feature_dim = net.classifier[2].in_features
        net.classifier[2] = nn.Identity()
    else:
        raise ValueError(f"Unsupported backbone_name: {backbone_name}, choose from {BACKBONE_CHOICES}")

    return net, feature_dim


class CropDiseaseModel(nn.Module):
    def __init__(
        self,
        backbone_name=BACKBONE_NAME,
        pretrained=True,
        num_health_classes=NUM_HEALTH_CLASSES,
        num_disease_classes=NUM_DISEASE_CLASSES,
        num_severity_classes=NUM_SEVERITY_CLASSES,
        dropout=0.3,
        include_severity_head=False,
    ):
        """
        backbone_name: one of BACKBONE_CHOICES
        pretrained: whether to load ImageNet pretrained weights
        num_disease_classes: set this to len(dataset.disease_to_idx) at
                              construction time, don't rely on the default
        include_severity_head: set True once you have real severity labels
                                to train against. Kept off by default since
                                neither active dataset has severity labels.
        """
        super().__init__()

        self.backbone_name = backbone_name
        self.backbone, feature_dim = _build_backbone(backbone_name, pretrained)
        self.include_severity_head = include_severity_head

        self.dropout = nn.Dropout(p=dropout)

        self.health_head = nn.Linear(feature_dim, num_health_classes)
        self.disease_head = nn.Linear(feature_dim, num_disease_classes)

        if include_severity_head:
            self.severity_head = nn.Linear(feature_dim, num_severity_classes)
        else:
            self.severity_head = None

    def forward(self, x):
        features = self.backbone(x)
        features = self.dropout(features)

        health_logits = self.health_head(features)
        disease_logits = self.disease_head(features)

        output = {
            "health_logits": health_logits,
            "disease_logits": disease_logits,
        }

        if self.include_severity_head:
            output["severity_logits"] = self.severity_head(features)

        return output


def compute_consistency_loss(disease_logits, health_logits, healthy_disease_idx):
    """
    Penalizes disagreement between the two heads. The disease head implicitly
    knows health status too (whichever disease classes are "healthy" for
    their crop), so this compares that implied health distribution against
    the health head's own output and pulls them together.

    healthy_disease_idx: 1D long tensor of disease class indices whose class
                          name corresponds to "healthy" (e.g. bitter_gourd__healthy,
                          cucumber__healthy), on the same device as the logits.
    """
    disease_probs = F.softmax(disease_logits, dim=1)
    healthy_mass = disease_probs.index_select(1, healthy_disease_idx).sum(dim=1)
    healthy_mass = healthy_mass.clamp(1e-6, 1 - 1e-6)
    implied_health_probs = torch.stack([healthy_mass, 1 - healthy_mass], dim=1)

    health_probs = F.softmax(health_logits, dim=1)
    return F.mse_loss(implied_health_probs, health_probs)


def compute_multi_task_loss(
    outputs, batch, health_weight=1.0, disease_weight=1.0, severity_weight=0.0,
    consistency_weight=0.0, healthy_disease_idx=None,
    health_class_weights=None, disease_class_weights=None,
):
    """
    Combine losses from each active head into a single scalar loss.

    outputs: dict returned by CropDiseaseModel.forward
    batch: dict returned by the active dataset's __getitem__ (collated by DataLoader),
           expected to contain 'health_label' and 'disease_label' tensors,
           and 'severity_label' if severity_weight > 0
    consistency_weight: if > 0, adds compute_consistency_loss to the total.
                         Requires healthy_disease_idx to be set.
    health_class_weights: optional 1D tensor of per-class weights (length
                          num_health_classes), same device as logits. See
                          train.py's compute_class_weights.
    disease_class_weights: same, length num_disease_classes.
    """
    health_criterion = nn.CrossEntropyLoss(weight=health_class_weights)
    disease_criterion = nn.CrossEntropyLoss(weight=disease_class_weights)

    health_loss = health_criterion(outputs["health_logits"], batch["health_label"])
    disease_loss = disease_criterion(outputs["disease_logits"], batch["disease_label"])

    total_loss = health_weight * health_loss + disease_weight * disease_loss

    loss_breakdown = {
        "health_loss": health_loss.item(),
        "disease_loss": disease_loss.item(),
    }

    if severity_weight > 0 and "severity_logits" in outputs:
        severity_criterion = nn.CrossEntropyLoss()
        severity_loss = severity_criterion(outputs["severity_logits"], batch["severity_label"])
        total_loss = total_loss + severity_weight * severity_loss
        loss_breakdown["severity_loss"] = severity_loss.item()

    if consistency_weight > 0 and healthy_disease_idx is not None:
        consistency_loss = compute_consistency_loss(
            outputs["disease_logits"], outputs["health_logits"], healthy_disease_idx,
        )
        total_loss = total_loss + consistency_weight * consistency_loss
        loss_breakdown["consistency_loss"] = consistency_loss.item()

    return total_loss, loss_breakdown


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = CropDiseaseModel(backbone_name="efficientnet_b0", pretrained=True)
    model.to(device)

    dummy_images = torch.randn(4, 3, 224, 224).to(device)
    outputs = model(dummy_images)

    print(f"Device: {device}")
    print(f"Health logits shape: {outputs['health_logits'].shape}")
    print(f"Disease logits shape: {outputs['disease_logits'].shape}")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")