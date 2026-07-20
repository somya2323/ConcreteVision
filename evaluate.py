"""
evaluate.py

Evaluate trained ResNet50 model on validation dataset.

Author: Somya Raj
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from dataset import BuildingDataset
from models import get_resnet50


# ==========================================================
# CONFIGURATION
# ==========================================================

CSV_FILE = "dataset.csv"
MODEL_PATH = "best_model.pth"

BATCH_SIZE = 16
NUM_CLASSES = 5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 60)
print("Device :", DEVICE)
print("=" * 60)


# ==========================================================
# LOAD DATASET
# ==========================================================

dataset = BuildingDataset(CSV_FILE)
print("Dataset object created")
print("Dataset length:", len(dataset))
print("Trying first sample...")
image, label = dataset[0]
print("First sample loaded successfully")

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size

_, val_dataset = random_split(dataset, [train_size, val_size])

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("Validation Images :", len(val_dataset))


# ==========================================================
# LOAD MODEL
# ==========================================================

model = get_resnet50(NUM_CLASSES)

model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))

model = model.to(DEVICE)

model.eval()

print("Model Loaded Successfully!")


# ==========================================================
# LOSS FUNCTION
# ==========================================================

criterion = nn.BCEWithLogitsLoss()


# ==========================================================
# EVALUATION
# ==========================================================

running_loss = 0

all_labels = []
all_predictions = []

with torch.no_grad():

   for batch_idx, (images, labels) in enumerate(val_loader):

    if batch_idx % 20 == 0:
        print(f"Processing batch {batch_idx}/{len(val_loader)}")

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)

        loss = criterion(outputs, labels)

        running_loss += loss.item()

        predictions = (torch.sigmoid(outputs) > 0.5).float()

        all_labels.extend(labels.cpu().numpy())
        all_predictions.extend(predictions.cpu().numpy())


# ==========================================================
# METRICS
# ==========================================================

accuracy = accuracy_score(all_labels, all_predictions)
precision = precision_score(
    all_labels,
    all_predictions,
    average="micro",
    zero_division=0
)
recall = recall_score(
    all_labels,
    all_predictions,
    average="micro",
    zero_division=0
)
f1 = f1_score(
    all_labels,
    all_predictions,
    average="micro",
    zero_division=0
)

print("\n========== Evaluation Results ==========")
print(f"Validation Loss : {running_loss/len(val_loader):.4f}")
print(f"Accuracy        : {accuracy:.4f}")
print(f"Precision       : {precision:.4f}")
print(f"Recall          : {recall:.4f}")
print(f"F1 Score        : {f1:.4f}")
print("========================================")