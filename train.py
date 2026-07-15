"""
train.py

Training script for Building Surface Defect Classification

Author: Somya Raj
Project: Explainable Swin Transformer for Multi-Label Building Surface Defect Classification
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torch.optim import Adam

from dataset import BuildingDataset
from models import get_resnet50


# ==========================================================
# CONFIGURATION
# ==========================================================

CSV_FILE = "dataset.csv"

BATCH_SIZE = 16

EPOCHS = 10

LEARNING_RATE = 0.0001

NUM_CLASSES = 5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 60)
print("Device :", DEVICE)
print("=" * 60)
# ==========================================================
# LOAD DATASET
# ==========================================================

print("\nLoading Dataset...")

dataset = BuildingDataset(CSV_FILE)

print("Total Images :", len(dataset))

# ==========================================================
# TRAIN / VALIDATION SPLIT
# ==========================================================

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size

train_dataset, val_dataset = random_split(
    dataset,
    [train_size, val_size]
)

print("Training Images :", len(train_dataset))
print("Validation Images :", len(val_dataset))

# ==========================================================
# DATALOADERS
# ==========================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("\nDataLoaders Created Successfully!")
# ==========================================================
# LOAD MODEL
# ==========================================================

print("\nLoading ResNet50 Model...")

model = get_resnet50(NUM_CLASSES)

model = model.to(DEVICE)

print("Model Loaded Successfully!")

# ==========================================================
# LOSS FUNCTION
# ==========================================================

criterion = nn.BCEWithLogitsLoss()

print("Loss Function : BCEWithLogitsLoss")

# ==========================================================
# OPTIMIZER
# ==========================================================

optimizer = Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

print("Optimizer : Adam")
# ==========================================================
# TRAINING LOOP
# ==========================================================

print("\nStarting Training...\n")

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        # Clear previous gradients
        optimizer.zero_grad()

        # Forward pass
        outputs = model(images)

        # Compute loss
        loss = criterion(outputs, labels)

        # Backpropagation
        loss.backward()

        # Update model weights
        optimizer.step()

        running_loss += loss.item()

    epoch_loss = running_loss / len(train_loader)

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] "
        f"Training Loss: {epoch_loss:.4f}"
    )

print("\nTraining Completed!")