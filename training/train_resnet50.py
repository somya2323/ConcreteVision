"""
train_resnet50.py

Training script for ResNet50 on the MBDD2025 dataset.

Author: Somya Raj
Project: Explainable ResNet50 for Multi-Label Building Surface Defect Classification
"""

import os
import time
import copy
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
)

from models.dataset import BuildingDataset
from models.models import get_resnet50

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
# DATASETS
# ==========================================================

train_dataset = BuildingDataset(TRAIN_CSV)
val_dataset = BuildingDataset(VAL_CSV)

# ==========================================================
# DATALOADERS
# ==========================================================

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

print(f"Training Images  : {len(train_dataset)}")
print(f"Validation Images: {len(val_dataset)}")

# ==========================================================
# MODEL
# ==========================================================

model = get_resnet50(num_classes=5)
model = model.to(device)

# ==========================================================
# LOSS
# ==========================================================

criterion = nn.BCEWithLogitsLoss()

# ==========================================================
# OPTIMIZER
# ==========================================================

optimizer = Adam(
    model.parameters(),
    lr=LEARNING_RATE,
)

# ==========================================================
# LEARNING RATE SCHEDULER
# ==========================================================

scheduler = CosineAnnealingLR(
    optimizer,
    T_max=NUM_EPOCHS,
)

# ==========================================================
# AMP
# ==========================================================

scaler = torch.cuda.amp.GradScaler()

# ==========================================================
# HISTORY
# ==========================================================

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
                "best_resnet50.pth"
            )
        )

        print("✅ Best model saved!")