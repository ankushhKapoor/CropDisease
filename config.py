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
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 4

HEALTH_WEIGHT = 1.0
DISEASE_WEIGHT = 1.0
SEVERITY_WEIGHT = 0.0

USE_AMP = True

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESUME_FROM = None