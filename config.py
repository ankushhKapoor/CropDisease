from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

BACKBONE = "efficientnet_b0"

# Matches actual OLID I folder crop names (bitter_gourd__*, cucumber__*).
CROP_FILTER = ["bitter_gourd", "cucumber"]

# Matches dataset_freshrotten.py's post-typo-fix crop names.
FRESHROTTEN_CROP_FILTER = ["bitter_gourd", "cucumber", "bellpepper"]

# Where you put the manually downloaded + cleaned OLID folders.
DISEASE_DATA_ROOT = PROJECT_ROOT / "data" / "olid_disease"

IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 20
LR = 3e-4
WEIGHT_DECAY = 5e-3
NUM_WORKERS = 4

# Pretrained backbone gets a fraction of LR (heads are randomly initialized
# and need to move faster than the pretrained features do). 0.1 means the
# backbone trains at LR * 0.1 while the heads train at the full LR.
BACKBONE_LR_MULT = 0.1

# Epochs of linear LR warmup before the cosine schedule kicks in. Helps
# avoid large early gradients (from the randomly initialized heads) from
# disturbing the pretrained backbone weights before the heads settle down.
WARMUP_EPOCHS = 2

HEALTH_WEIGHT = 1.0
# Disease task is harder (11 imbalanced classes) and keeps improving well
# past the point health saturates, so it gets more weight in the loss.
DISEASE_WEIGHT = 1.5
SEVERITY_WEIGHT = 0.0

CONSISTENCY_WEIGHT = 0.3

USE_AMP = True

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESUME_FROM = None