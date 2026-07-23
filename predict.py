"""
predict.py

Predict building surface defects using a trained
ResNet50 or Swin Transformer.

Author: Somya Raj
"""

import os
import torch
from PIL import Image
from torchvision import transforms

from models.models import get_resnet50, get_swin_model

from config import (
    IMAGE_SIZE,
    CHECKPOINT_DIR,
)

# ==========================================================
# SELECT MODEL
# ==========================================================

MODEL_TYPE = "swin"      # Change to "resnet" if required

# ==========================================================
# MODEL PATH
# ==========================================================

if MODEL_TYPE == "resnet":
    MODEL_PATH = os.path.join(
        CHECKPOINT_DIR,
        "best_resnet50.pth"
    )
    model = get_resnet50(num_classes=5)

else:
    MODEL_PATH = os.path.join(
        CHECKPOINT_DIR,
        "best_swin.pth"
    )
    model = get_swin_model(num_classes=5)

# ==========================================================
# CLASS NAMES
# ==========================================================

CLASS_NAMES = [
    "crack",
    "leakage",
    "corrosion",
    "abscission",
    "bulge"
]

# ==========================================================
# DEVICE
# ==========================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 60)
print("Device :", DEVICE)
print("Model  :", MODEL_TYPE.upper())
print("=" * 60)

# ==========================================================
# IMAGE TRANSFORM
# ==========================================================

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ==========================================================
# LOAD MODEL
# ==========================================================

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )
)

model.to(DEVICE)
model.eval()

print("Model loaded successfully!")

# ==========================================================
# INPUT IMAGE
# ==========================================================

IMAGE_PATH = input("\nEnter image path: ").strip().strip('"')

if not os.path.exists(IMAGE_PATH):
    raise FileNotFoundError(f"Image not found:\n{IMAGE_PATH}")

# ==========================================================
# LOAD IMAGE
# ==========================================================

image = Image.open(IMAGE_PATH).convert("RGB")
image = transform(image)
image = image.unsqueeze(0).to(DEVICE)

# ==========================================================
# PREDICTION
# ==========================================================

with torch.no_grad():

    outputs = model(image)

    probabilities = torch.sigmoid(outputs).cpu().numpy()[0]

# ==========================================================
# RESULTS
# ==========================================================

print("\n" + "=" * 60)
print("Prediction Results")
print("=" * 60)

detected = False

for class_name, score in zip(CLASS_NAMES, probabilities):

    print(f"{class_name:<12}: {score:.4f}")

print("\nDetected Defects")

for class_name, score in zip(CLASS_NAMES, probabilities):

    if score >= 0.5:
        detected = True
        print(f"✓ {class_name}")

if not detected:
    print("No defect detected.")

print("=" * 60)