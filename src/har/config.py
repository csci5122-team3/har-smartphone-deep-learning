"""Project-wide settings: paths, dataset constants and training hyper-parameters."""
import os
from pathlib import Path

# ---------------------------------------------------------------- paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("HAR_DATA_DIR", PROJECT_ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"                 # UCI download (git-ignored)
PROCESSED_DIR = DATA_DIR / "processed"     # cleaned, person-split arrays
OUTPUT_DIR = Path(os.environ.get("HAR_OUTPUT_DIR", PROJECT_ROOT / "outputs"))
FIG_DIR = OUTPUT_DIR / "figures"
ARCH_DIR = FIG_DIR / "architectures"
MODEL_DIR = OUTPUT_DIR / "models"          # trained .keras files (git-ignored)

# ---------------------------------------------------------------- dataset
UCI_URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
DATASET_FOLDER = "UCI HAR Dataset"
SAMPLING_HZ = 50
SIGNALS = ["body_acc_x", "body_acc_y", "body_acc_z",
           "body_gyro_x", "body_gyro_y", "body_gyro_z",
           "total_acc_x", "total_acc_y", "total_acc_z"]
N_CLASSES = 6
SHORT_LABELS = ["Walk", "Up", "Down", "Sit", "Stand", "Lay"]
EXPECTED_SHAPES = {"train": (7352, 128, 9), "test": (2947, 128, 9)}

# ---------------------------------------------------------------- training
SEED = 42
SEEDS = [42, 7, 123]            # every model is trained with 3 seeds
VAL_FRACTION = 0.2              # round 1: hold out ~20% of training PEOPLE (5 of 21)
N_FOLDS = 4                     # round 2: person-wise GroupKFold
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
L2_WEIGHT = 1e-4
MAX_EPOCHS = 60
EARLY_STOP_PATIENCE = 8
LR_FACTOR = 0.5
LR_PATIENCE = 4
MIN_LR = 1e-5
MIN_FINAL_EPOCHS = 5            # final retrain uses max(5, median best CV epoch)

# ---------------------------------------------------------------- models / experiments
ROUND1_MODELS = ["ANN (561 engineered features)", "ANN (raw signals)", "1D-CNN", "LSTM", "GRU"]
CANDIDATES = ROUND1_MODELS + ["CNN-GRU (blended)", "Hybrid (1D-CNN raw + ANN 561 features)"]
EXP_MODELS = ["1D-CNN", "GRU"]
SENSOR_SETS = {"Accelerometer only (6 ch)": [0, 1, 2, 6, 7, 8],
               "Gyroscope only (3 ch)": [3, 4, 5],
               "Both (9 ch)": list(range(9))}
WINDOW_LENGTHS = {"0.64 s": 32, "1.28 s": 64, "1.92 s": 96, "2.56 s": 128}

# short file-safe names (saved models) and architecture-diagram names
SLUGS = {"ANN (561 engineered features)": "ann_561", "ANN (raw signals)": "ann_raw", "1D-CNN": "cnn1d",
         "LSTM": "lstm", "GRU": "gru", "CNN-GRU (blended)": "cnn_gru",
         "Hybrid (1D-CNN raw + ANN 561 features)": "hybrid"}
ARCH_NAMES = {"Hybrid (1D-CNN raw + ANN 561 features)": "Hybrid", "1D-CNN": "1D-CNN", "GRU": "GRU", "LSTM": "LSTM",
              "CNN-GRU (blended)": "CNN-GRU", "ANN (raw signals)": "ANN_raw", "ANN (561 engineered features)": "ANN_561"}

TEAM = ["Supritha Kulkarni", "Ramu Kambala", "Sai Aravind Nelluri"]

# ---------------------------------------------------------------- quick mode (smoke test only)
# HAR_QUICK=1 trains 1 seed for at most 2 epochs and skips full-size shape checks. Never use for reported results.
QUICK = os.environ.get("HAR_QUICK") == "1"
if QUICK:
    SEEDS = [42]
    MAX_EPOCHS = 2
    EARLY_STOP_PATIENCE = 1
    MIN_FINAL_EPOCHS = 1
STRICT_CHECKS = not QUICK
