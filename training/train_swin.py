"""
train_swin.py

Training script for Swin Transformer on the MBDD2025 dataset.

Author: Somya Raj
Project: Explainable Building Surface Defect Classification
"""

import os
import copy
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
)

from models.dataset import BuildingDataset
from models.models import get_swin_model

from config import (
    TRAIN_CSV,
    VAL_CSV,
    BATCH_SIZE,
    NUM_EPOCHS,
    LEARNING_RATE,
    CHECKPOINT_DIR,
    METRIC_DIR,
    PLOT_DIR,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 60)
print("Device :", device)
print("=" * 60)

train_dataset = BuildingDataset(TRAIN_CSV)
val_dataset = BuildingDataset(VAL_CSV)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=2,
    pin_memory=True,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2,
    pin_memory=True,
)

model = get_swin_model(num_classes=5).to(device)

criterion = nn.BCEWithLogitsLoss()

optimizer = AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
)

scheduler = CosineAnnealingLR(
    optimizer,
    T_max=NUM_EPOCHS,
)

scaler = torch.cuda.amp.GradScaler()

history = {
    "train_loss": [],
    "val_loss": [],
    "f1": [],
    "precision": [],
    "recall": [],
}

best_f1 = 0.0
best_weights = copy.deepcopy(model.state_dict())
# ==========================================================
# TRAINING LOOP
# ==========================================================

for epoch in range(NUM_EPOCHS):

    print(f"\nEpoch [{epoch + 1}/{NUM_EPOCHS}]")
    print("-" * 60)

    # -------------------------------
    # TRAIN
    # -------------------------------

    model.train()

    train_loss = 0.0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        with torch.cuda.amp.autocast():

            outputs = model(images)

            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        train_loss += loss.item()

    train_loss /= len(train_loader)

    # -------------------------------
    # VALIDATION
    # -------------------------------

    model.eval()

    val_loss = 0.0

    all_labels = []
    all_predictions = []

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            val_loss += loss.item()

            predictions = torch.sigmoid(outputs)
            predictions = (predictions > 0.5).float()

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())

    val_loss /= len(val_loader)

    f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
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

    scheduler.step()

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["f1"].append(f1)
    history["precision"].append(precision)
    history["recall"].append(recall)

    print(f"Train Loss : {train_loss:.4f}")
    print(f"Val Loss   : {val_loss:.4f}")
    print(f"F1 Score   : {f1:.4f}")
    print(f"Precision  : {precision:.4f}")
    print(f"Recall     : {recall:.4f}")

    if f1 > best_f1:

        best_f1 = f1
        best_weights = copy.deepcopy(model.state_dict())

        torch.save(
            best_weights,
            os.path.join(
                CHECKPOINT_DIR,
                "best_swin.pth"
            )
        )

        print("✅ Best Swin model saved!")
        # ==========================================================
# SAVE BEST MODEL
# ==========================================================

model.load_state_dict(best_weights)

torch.save(
    model.state_dict(),
    os.path.join(
        CHECKPOINT_DIR,
        "final_swin.pth"
    )
)

print("\nTraining Finished Successfully!")
print(f"Best Validation F1 Score: {best_f1:.4f}")

# ==========================================================
# SAVE METRICS
# ==========================================================

metrics_df = pd.DataFrame(history)

metrics_path = os.path.join(
    METRIC_DIR,
    "swin_metrics.csv"
)

metrics_df.to_csv(
    metrics_path,
    index=False
)

print(f"Metrics saved to: {metrics_path}")

# ==========================================================
# LOSS CURVE
# ==========================================================

plt.figure(figsize=(8, 5))

plt.plot(
    history["train_loss"],
    label="Train Loss",
    linewidth=2
)

plt.plot(
    history["val_loss"],
    label="Validation Loss",
    linewidth=2
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Swin Transformer Training Loss")

plt.legend()

loss_plot = os.path.join(
    PLOT_DIR,
    "swin_loss.png"
)

plt.savefig(loss_plot, dpi=300)
plt.close()

# ==========================================================
# F1 SCORE CURVE
# ==========================================================

plt.figure(figsize=(8, 5))

plt.plot(
    history["f1"],
    label="Validation F1",
    linewidth=2
)

plt.xlabel("Epoch")
plt.ylabel("F1 Score")
plt.title("Swin Transformer Validation F1")

plt.legend()

f1_plot = os.path.join(
    PLOT_DIR,
    "swin_f1.png"
)

plt.savefig(f1_plot, dpi=300)
plt.close()

print(f"Loss curve saved to: {loss_plot}")
print(f"F1 curve saved to: {f1_plot}")

print("=" * 60)
print("Swin Transformer Training Complete")
print("=" * 60)