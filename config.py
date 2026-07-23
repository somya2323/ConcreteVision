import os

# ==========================
# Project Paths
# ==========================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CSV_DIR = os.path.join(BASE_DIR, "csv")
DATASET_DIR = os.path.join(BASE_DIR, "datasets", "MBDD2025")

IMAGE_DIR = os.path.join(DATASET_DIR, "JPEGImages")
ANNOTATION_DIR = os.path.join(DATASET_DIR, "Annotations")

TRAIN_CSV = os.path.join(CSV_DIR, "train_groups.csv")
VAL_CSV = os.path.join(CSV_DIR, "val_groups.csv")

# ==========================
# Output Paths
# ==========================

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
LOG_DIR = os.path.join(OUTPUT_DIR, "logs")
METRIC_DIR = os.path.join(OUTPUT_DIR, "metrics")
PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")

# Create output folders if they don't exist
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(METRIC_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)

# ==========================
# Training Parameters
# ==========================

IMAGE_SIZE = 224

BATCH_SIZE = 32

NUM_EPOCHS = 25

LEARNING_RATE = 1e-4

NUM_CLASSES = 5

RANDOM_SEED = 42