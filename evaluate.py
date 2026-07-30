"""
evaluate.py

Evaluation script for ResNet50 / Swin Transformer

Author: Somya Raj
"""

# ==========================================================
# IMPORTS
# ==========================================================

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from tqdm import tqdm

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
# COMMAND LINE ARGUMENTS
# ==========================================================

parser = argparse.ArgumentParser(
    description="Evaluate ResNet50 or Swin Transformer"
)

parser.add_argument(
    "--model",
    type=str,
    default="resnet",
    choices=["resnet", "swin"],
    help="Model to evaluate"
)

args = parser.parse_args()

MODEL_TYPE = args.model.lower()

print("=" * 60)
print(f"Selected Model : {MODEL_TYPE.upper()}")
print("=" * 60)

# ==========================================================
# DEVICE
# ==========================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Device : {device}")

# ==========================================================
# DATASET
# ==========================================================

print("\nLoading validation dataset...")

val_dataset = BuildingDataset(VAL_CSV)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=False,
)

print(f"Validation Images : {len(val_dataset)}")

# ==========================================================
# LOAD MODEL
# ==========================================================

if MODEL_TYPE == "resnet":

    print("\nLoading ResNet50...")

    model = get_resnet50(num_classes=5)

    checkpoint = os.path.join(
        CHECKPOINT_DIR,
        "best_resnet50.pth"
    )

elif MODEL_TYPE == "swin":

    print("\nLoading Swin Transformer...")

    model = get_swin_model(num_classes=5)

    checkpoint = os.path.join(
        CHECKPOINT_DIR,
        "best_swin.pth"
    )

else:
    raise ValueError("Invalid model selected.")

print(f"Checkpoint : {checkpoint}")

if not os.path.exists(checkpoint):
    raise FileNotFoundError(
        f"\nCheckpoint not found:\n{checkpoint}"
    )

model.load_state_dict(
    torch.load(
        checkpoint,
        map_location=device
    )
)

model = model.to(device)
model.eval()

print(f"{MODEL_TYPE.upper()} loaded successfully.")

# ==========================================================
# LOSS FUNCTION
# ==========================================================

criterion = nn.BCEWithLogitsLoss()

running_loss = 0.0

all_labels = []
all_predictions = []
all_probabilities = []

print("\nStarting Evaluation...")
print("=" * 60)
# ==========================================================
# EVALUATION LOOP
# ==========================================================

with torch.no_grad():

    for images, labels in tqdm(
        val_loader,
        desc="Evaluating",
        unit="batch"
    ):

        images = images.to(device)
        labels = labels.to(device)

        # Forward Pass
        outputs = model(images)

        # Compute Loss
        loss = criterion(outputs, labels)

        running_loss += loss.item()

        # Convert logits to probabilities
        probabilities = torch.sigmoid(outputs)

        # Threshold predictions
        predictions = (probabilities > 0.5).float()

        # Store results
        all_labels.extend(
            labels.cpu().numpy()
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_probabilities.extend(
            probabilities.cpu().numpy()
        )

# ==========================================================
# AVERAGE LOSS
# ==========================================================

avg_loss = running_loss / len(val_loader)

# ==========================================================
# CONVERT TO NUMPY
# ==========================================================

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
# CLASS NAMES
# ==========================================================

CLASS_NAMES = [
    "crack",
    "leakage",
    "corrosion",
    "abscission",
    "bulge",
]

# ==========================================================
# CLASSIFICATION REPORT
# ==========================================================

report = classification_report(
    all_labels,
    all_predictions,
    target_names=CLASS_NAMES,
    output_dict=True,
    zero_division=0,
)

print("\nPer-Class Performance")
print("=" * 60)

metrics = []
# ==========================================================
# PER-CLASS METRICS
# ==========================================================

for class_name in CLASS_NAMES:

    class_precision = report[class_name]["precision"]
    class_recall = report[class_name]["recall"]
    class_f1 = report[class_name]["f1-score"]
    support = report[class_name]["support"]

    print(
        f"{class_name:<12}"
        f" Precision: {class_precision:.4f}"
        f" Recall: {class_recall:.4f}"
        f" F1: {class_f1:.4f}"
        f" Support: {support}"
    )

    metrics.append({
        "Class": class_name,
        "Precision": class_precision,
        "Recall": class_recall,
        "F1 Score": class_f1,
        "Support": support
    })
# ==========================================================
# SAVE PER-CLASS METRICS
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

print("\nPer-class metrics saved:")
print(metrics_file)

# ==========================================================
# CONFUSION MATRICES
# ==========================================================

cms = multilabel_confusion_matrix(
    all_labels,
    all_predictions
)

print("\nGenerating confusion matrices...")

for i, cm in enumerate(cms):

    plt.figure(figsize=(4, 4))

    plt.imshow(cm, cmap="Blues")

    plt.title(
        f"{MODEL_TYPE.upper()} - {CLASS_NAMES[i]}"
    )

    plt.xticks(
        [0, 1],
        ["Negative", "Positive"]
    )

    plt.yticks(
        [0, 1],
        ["Negative", "Positive"]
    )

    for row in range(2):
        for col in range(2):

            plt.text(
                col,
                row,
                str(cm[row, col]),
                ha="center",
                va="center",
                fontsize=12,
            )

    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.tight_layout()

    plot_path = os.path.join(
        PLOT_DIR,
        f"{MODEL_TYPE}_{CLASS_NAMES[i]}_confusion_matrix.png"
    )

    plt.savefig(
        plot_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

print("Confusion matrices saved successfully.")
# ==========================================================
# SAVE SUMMARY
# ==========================================================

summary = pd.DataFrame({
    "Metric": [
        "Validation Loss",
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score"
    ],
    "Value": [
        avg_loss,
        accuracy,
        precision,
        recall,
        f1
    ]
})

summary_file = os.path.join(
    METRIC_DIR,
    f"{MODEL_TYPE}_summary.csv"
)

summary.to_csv(
    summary_file,
    index=False
)

print("\nSummary saved:")
print(summary_file)

# ==========================================================
# FINAL REPORT
# ==========================================================

print("\n" + "=" * 60)
print("FINAL EVALUATION SUMMARY")
print("=" * 60)

print(f"Model            : {MODEL_TYPE.upper()}")
print(f"Validation Loss  : {avg_loss:.4f}")
print(f"Accuracy         : {accuracy:.4f}")
print(f"Precision        : {precision:.4f}")
print(f"Recall           : {recall:.4f}")
print(f"F1 Score         : {f1:.4f}")

print("=" * 60)
print("Evaluation Completed Successfully!")
print("=" * 60)

print("\nGenerated Files:")

print(f"• {metrics_file}")
print(f"• {summary_file}")

for class_name in CLASS_NAMES:
    print(
        os.path.join(
            PLOT_DIR,
            f"{MODEL_TYPE}_{class_name}_confusion_matrix.png"
        )
    )

print("\nDone.")