from pathlib import Path
import os

# ==========================================================
# Project Root
# ==========================================================

if os.path.exists("/kaggle/worlking"):
    PROJECT_ROOT = Path("kaggle/working")
else:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ==========================================================
# Data
# ==========================================================

DATA_DIR = PROJECT_ROOT / "data"

TRAIN_DATA = DATA_DIR / "train.csv"

TEST_DATA = DATA_DIR / "test.csv"

TOKENIZER_FILE = DATA_DIR / "tokenizer.json"

# ==========================================================
# Checkpoints
# ==========================================================

CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"

BEST_MODEL_FILE = CHECKPOINTS_DIR / "best_model.pth"
LAST_CHECKPOINT_FILE = CHECKPOINTS_DIR / "last_checkpoint.pth"


# ==========================================================
# Outputs
# ==========================================================

OUTPUTS_DIR = PROJECT_ROOT / "outputs"

HISTORY_FILE = OUTPUTS_DIR / "history.csv"
LOSS_PLOT_FILE = OUTPUTS_DIR / "loss_curve.png"
ACCURACY_PLOT_FILE = OUTPUTS_DIR / "accuracy_curve.png"