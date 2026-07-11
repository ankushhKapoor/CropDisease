"""
model.py

Multi-head crop disease/condition classification model.

Architecture:
    Pretrained CNN backbone (default: EfficientNet-B0)
            |
      shared feature vector
            |
      ------+------
      |            |
  health head   disease head
  (2 classes)   (N classes, set dynamically per dataset)

Backbone is a config parameter so switching to a different EfficientNet
variant (e.g. efficientnet_v2_s) later only requires changing BACKBONE_NAME
or passing a different backbone_name argument, no other code changes needed.

NUM_DISEASE_CLASSES below is just a fallback default for standalone testing
(`python model.py`). In practice train.py always overrides this with
len(dataset.disease_to_idx), since the actual class count depends on which
dataset is active:
    - dataset.py (OLID, priority disease model): 11 classes
      (bitter_gourd: DM, healthy, JAS, K, K_Mg, LS, N_K -- 7 classes
       cucumber: healthy, K, N, N_K -- 4 classes)
    - dataset_freshrotten.py (fresh/rotten, secondary): 6 classes
      (fresh/rotten x bellpepper/bitter_gourd/cucumber)

Designed for 6GB VRAM: EfficientNet-B0 is the default since it comfortably
fits larger batch sizes at 224x224 on limited memory. Mixed precision
(torch.amp) is used during training via train.py to save memory further.
"""

import torch
import torch.nn as nn
import torchvision.models as models


# Default backbone. Change to "efficientnet_v2_s" later if you want to try
# the larger model, no other code needs to change.
BACKBONE_NAME = "efficientnet_b0"

# Number of output classes for each head. NUM_DISEASE_CLASSES here is only
# a fallback for standalone testing -- train.py always passes the real,
# dataset-derived count.
NUM_HEALTH_CLASSES = 2
NUM_DISEASE_CLASSES = 11
NUM_SEVERITY_CLASSES = 2  # placeholder: "none" and "unknown" for now


def _build_backbone(backbone_name, pretrained=True):
    """
    Build a torchvision EfficientNet backbone and strip its classifier head,
    returning the backbone module and the size of its output feature vector.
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
    else:
        raise ValueError(f"Unsupported backbone_name: {backbone_name}")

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
        backbone_name: "efficientnet_b0" or "efficientnet_v2_s"
        pretrained: whether to load ImageNet pretrained weights
        num_disease_classes: set this to len(dataset.disease_to_idx) at
                              construction time, don't rely on the default
        include_severity_head: set True once you have real severity labels
                                to train against. Kept off by default since
                                neither active dataset has severity labels.
        """
        super().__init__()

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


def compute_multi_task_loss(outputs, batch, health_weight=1.0, disease_weight=1.0, severity_weight=0.0):
    """
    Combine losses from each active head into a single scalar loss.

    outputs: dict returned by CropDiseaseModel.forward
    batch: dict returned by the active dataset's __getitem__ (collated by DataLoader),
           expected to contain 'health_label' and 'disease_label' tensors,
           and 'severity_label' if severity_weight > 0
    """
    criterion = nn.CrossEntropyLoss()

    health_loss = criterion(outputs["health_logits"], batch["health_label"])
    disease_loss = criterion(outputs["disease_logits"], batch["disease_label"])

    total_loss = health_weight * health_loss + disease_weight * disease_loss

    loss_breakdown = {
        "health_loss": health_loss.item(),
        "disease_loss": disease_loss.item(),
    }

    if severity_weight > 0 and "severity_logits" in outputs:
        severity_loss = criterion(outputs["severity_logits"], batch["severity_label"])
        total_loss = total_loss + severity_weight * severity_loss
        loss_breakdown["severity_loss"] = severity_loss.item()

    return total_loss, loss_breakdown


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = CropDiseaseModel(backbone_name="efficientnet_b0", pretrained=True)
    model.to(device)

    # Sanity check with a dummy batch
    dummy_images = torch.randn(4, 3, 224, 224).to(device)
    outputs = model(dummy_images)

    print(f"Device: {device}")
    print(f"Health logits shape: {outputs['health_logits'].shape}")
    print(f"Disease logits shape: {outputs['disease_logits'].shape}")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")