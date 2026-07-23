"""
evaluate.py

Evaluation script for ResNet50 / Swin Transformer

Author: Somya Raj
"""

import os
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    multilabel_confusion_matrix,
)

from models.dataset import BuildingDataset
from models.models import get_resnet50, get_swin_model

from config import (
    VAL_CSV,
    BATCH_SIZE,
    CHECKPOINT_DIR,
    METRIC_DIR,
    PLOT_DIR,
)

# ==========================================================
# SELECT MODEL
# ==========================================================

MODEL_TYPE = "resnet"      # "resnet" or "swin"

# ==========================================================
# DEVICE
# ==========================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 60)
print("Device :", device)
print("=" * 60)

# ==========================================================
# DATASET
# ==========================================================

val_dataset = BuildingDataset(VAL_CSV)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2,
    pin_memory=True,
)

print(f"Validation Images : {len(val_dataset)}")

# ==========================================================
# LOAD MODEL
# ==========================================================

if MODEL_TYPE == "resnet":

    model = get_resnet50(num_classes=5)

    checkpoint = os.path.join(
        CHECKPOINT_DIR,
        "best_resnet50.pth"
    )

else:

    model = get_swin_model(num_classes=5)

    checkpoint = os.path.join(
        CHECKPOINT_DIR,
        "best_swin.pth"
    )

model.load_state_dict(
    torch.load(checkpoint, map_location=device)
)

model = model.to(device)
model.eval()

print(f"{MODEL_TYPE.upper()} Loaded Successfully!")

# ==========================================================
# LOSS
# ==========================================================

criterion = nn.BCEWithLogitsLoss()

running_loss = 0.0

all_labels = []
all_predictions = []
all_probabilities = []
# ==========================================================
# EVALUATION LOOP
# ==========================================================

with torch.no_grad():

    for images, labels in val_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        loss = criterion(outputs, labels)

        running_loss += loss.item()

        probabilities = torch.sigmoid(outputs)

        predictions = (probabilities > 0.5).float()

        all_labels.extend(labels.cpu().numpy())

        all_predictions.extend(predictions.cpu().numpy())

        all_probabilities.extend(probabilities.cpu().numpy())

# ==========================================================
# AVERAGE LOSS
# ==========================================================

avg_loss = running_loss / len(val_loader)

# ==========================================================
# CONVERT TO NUMPY
# ==========================================================

import numpy as np

all_labels = np.array(all_labels)
all_predictions = np.array(all_predictions)
all_probabilities = np.array(all_probabilities)

# ==========================================================
# OVERALL METRICS
# ==========================================================

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

precision = precision_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

recall = recall_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

f1 = f1_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

print("\n" + "=" * 60)
print(f"Evaluation Results ({MODEL_TYPE.upper()})")
print("=" * 60)

print(f"Validation Loss : {avg_loss:.4f}")
print(f"Accuracy        : {accuracy:.4f}")
print(f"Precision       : {precision:.4f}")
print(f"Recall          : {recall:.4f}")
print(f"F1 Score        : {f1:.4f}")

print("=" * 60)
# ==========================================================
# PER-CLASS METRICS
# ==========================================================

CLASS_NAMES = [
    "crack",
    "leakage",
    "corrosion",
    "abscission",
    "bulge",
]

print("\nPer-Class Performance")
print("=" * 60)

report = classification_report(
    all_labels,
    all_predictions,
    target_names=CLASS_NAMES,
    output_dict=True,
    zero_division=0,
)

metrics = []

for class_name in CLASS_NAMES:

    precision = report[class_name]["precision"]
    recall = report[class_name]["recall"]
    f1 = report[class_name]["f1-score"]
    support = report[class_name]["support"]

    print(
        f"{class_name:<12}"
        f" Precision: {precision:.4f}"
        f" Recall: {recall:.4f}"
        f" F1: {f1:.4f}"
        f" Support: {support}"
    )

    metrics.append({
        "Class": class_name,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "Support": support
    })

# ==========================================================
# SAVE METRICS
# ==========================================================

metrics_df = pd.DataFrame(metrics)

metrics_file = os.path.join(
    METRIC_DIR,
    f"{MODEL_TYPE}_evaluation.csv"
)

metrics_df.to_csv(
    metrics_file,
    index=False
)

print("\nMetrics saved to:")
print(metrics_file)

# ==========================================================
# CONFUSION MATRICES
# ==========================================================

cms = multilabel_confusion_matrix(
    all_labels,
    all_predictions
)

for i, cm in enumerate(cms):

    plt.figure(figsize=(4,4))

    plt.imshow(cm, cmap="Blues")

    plt.title(f"{CLASS_NAMES[i]}")

    plt.xticks([0,1],["Negative","Positive"])
    plt.yticks([0,1],["Negative","Positive"])

    for row in range(2):
        for col in range(2):
            plt.text(
                col,
                row,
                str(cm[row, col]),
                ha="center",
                va="center",
                fontsize=12
            )

    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            PLOT_DIR,
            f"{CLASS_NAMES[i]}_confusion_matrix.png"
        ),
        dpi=300
    )

    plt.close()

print("\nConfusion matrices saved successfully.")

# ==========================================================
# SAVE SUMMARY
# ==========================================================

summary = pd.DataFrame({
    "Metric":[
        "Validation Loss",
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score"
    ],
    "Value":[
        avg_loss,
        accuracy,
        precision,
        recall,
        f1
    ]
})

summary.to_csv(
    os.path.join(
        METRIC_DIR,
        f"{MODEL_TYPE}_summary.csv"
    ),
    index=False
)

print("=" * 60)
print("Evaluation Completed Successfully")
print("=" * 60)