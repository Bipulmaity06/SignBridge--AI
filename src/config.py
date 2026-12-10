"""Central configuration for paths, class definitions, and hyperparameters."""

from pathlib import Path

# ---------------------------------------------------------------------------
# Directory & File Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
TESTS_DIR = BASE_DIR / "tests"

ALPHABET_DATASET_DIR = BASE_DIR / "asl_alphabet_train"
DIGITS_DATASET_DIR = BASE_DIR / "American Sign Language Digits Dataset"

LANDMARKS_CSV = DATA_DIR / "landmarks.csv"
EXTRACTION_REPORT_PATH = DATA_DIR / "extraction_report.txt"
TEST_SPLIT_PATH = DATA_DIR / "test_split.npz"

MLP_MODEL_PATH = MODELS_DIR / "mlp_model.keras"
RF_MODEL_PATH = MODELS_DIR / "rf_model.joblib"
SVM_MODEL_PATH = MODELS_DIR / "svm_model.joblib"
BEST_MODEL_PATH = MODELS_DIR / "best_model.keras"
SCALER_PATH = MODELS_DIR / "scaler.joblib"
LABELS_PATH = MODELS_DIR / "labels.json"
MODEL_META_PATH = MODELS_DIR / "model_meta.json"
HISTORY_PATH = MODELS_DIR / "training_history.json"

INSPECTION_REPORT_PATH = OUTPUTS_DIR / "dataset_inspection.txt"
CONFUSION_MATRIX_PATH = OUTPUTS_DIR / "confusion_matrix.png"
TRAINING_CURVES_PATH = OUTPUTS_DIR / "training_curves.png"
EVAL_METRICS_PATH = OUTPUTS_DIR / "evaluation_metrics.json"
REPORT_MD_PATH = OUTPUTS_DIR / "report.md"

# ---------------------------------------------------------------------------
# Class Definitions & Filtering
# ---------------------------------------------------------------------------
DIGITS = [str(i) for i in range(10)]
LETTERS = [chr(ord("A") + i) for i in range(26)]
CLASSES = DIGITS + LETTERS  # 36 classes: "0".."9", "A".."Z"

IGNORED_CLASSES = {"nothing", "space", "del"}
MIN_CLASS_IMAGES = 20  # Ignore tiny test folders below this threshold
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

# ---------------------------------------------------------------------------
# Landmark Extraction (MediaPipe Hands)
# ---------------------------------------------------------------------------
MAX_IMAGES_PER_CLASS = 1500
NUM_HANDS = 2
NUM_LANDMARKS_PER_HAND = 21
COORDS_PER_LANDMARK = 3
SINGLE_HAND_DIM = NUM_LANDMARKS_PER_HAND * COORDS_PER_LANDMARK  # 63
FEATURE_DIM = NUM_HANDS * SINGLE_HAND_DIM  # 126

MP_STATIC_IMAGE_MODE = True
MP_MAX_NUM_HANDS = 2
MP_MIN_DETECTION_CONFIDENCE = 0.5
MP_MIN_TRACKING_CONFIDENCE = 0.5

# Live webcam / video tracking thresholds
MP_LIVE_MIN_DETECTION_CONFIDENCE = 0.6
MP_LIVE_MIN_TRACKING_CONFIDENCE = 0.6

# ---------------------------------------------------------------------------
# Splitting & Data Augmentation
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
SEQUENCE_BLOCK_SIZE = 50  # Consecutive frame block size for group-aware split

AUGMENT_COPIES = 2
AUGMENT_ROTATION_DEG = 15.0
AUGMENT_SCALE_RANGE = (0.90, 1.10)
AUGMENT_JITTER_STD = 0.015
AUGMENT_MIRROR_PROB = 0.50

# ---------------------------------------------------------------------------
# Model Hyperparameters
# ---------------------------------------------------------------------------
MLP_HIDDEN_UNITS = (256, 128)
MLP_DROPOUT_RATES = (0.30, 0.25)
MLP_LEARNING_RATE = 1e-3
MLP_BATCH_SIZE = 64
MLP_EPOCHS = 100
EARLY_STOPPING_PATIENCE = 12
REDUCE_LR_PATIENCE = 5
REDUCE_LR_FACTOR = 0.5
MIN_LR = 1e-6

RF_N_ESTIMATORS = 300
SVM_C = 10.0

# ---------------------------------------------------------------------------
# Real-time Inference & Word Builder
# ---------------------------------------------------------------------------
SMOOTHING_WINDOW = 10
CONFIDENCE_THRESHOLD = 0.65
HOLD_DURATION_SEC = 1.5
CAMERA_INDEX = 0
