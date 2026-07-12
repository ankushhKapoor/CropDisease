from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

BACKBONE = "efficientnet_b0"

# Matches actual OLID I folder crop names (bitter_gourd__*, cucumber__*).
CROP_FILTER = ["bitter_gourd", "cucumber"]

# Matches dataset_freshrotten.py's post-typo-fix crop names.
FRESHROTTEN_CROP_FILTER = ["bitter_gourd", "cucumber", "bellpepper"]

# Where you put the manually downloaded + cleaned OLID folders.
DISEASE_DATA_ROOT = PROJECT_ROOT / "data" / "olid_disease"

# Mendeley "Plant Leaf Freshness and Disease Detection Dataset From
# Bangladesh" -- used as a pretraining source (see dataset_mendeley.py).
# Folder layout is nested: data/mendeley/<Crop Name>/<Condition>/*.jpg
# (fixed a typo here -- was "mendley", didn't match dataset_mendeley.py's
# actual DEFAULT_ROOT of "mendeley". Harmless before now only because
# train.py never actually passed this value through -- see train.py fix.)
MENDELEY_DATA_ROOT = PROJECT_ROOT / "data" / "mendeley"

# None trains on all 6 crops in the Mendeley set for a generic diseased-leaf
# feature extractor. Set to ["bitter_gourd", "cucumber"] to restrict it to
# just the crops you actually fine-tune on, if you want a tighter pretrain.
MENDELEY_CROP_FILTER = None

IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 20
LR = 3e-4
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 4

HEALTH_WEIGHT = 1.0
DISEASE_WEIGHT = 1.0
SEVERITY_WEIGHT = 0.0

CONSISTENCY_WEIGHT = 0.3

USE_AMP = True

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESUME_FROM = None