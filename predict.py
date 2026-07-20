"""
predict.py

Predict building surface defects using a trained ResNet50 model.

Author: Somya Raj
"""

import torch
from PIL import Image
from torchvision import transforms

from models import get_resnet50


# ==========================================================
# CONFIGURATION
# ==========================================================

MODEL_PATH = "best_model.pth"

CLASS_NAMES = [
    "crack",
    "leakage",
    "corrosion",
    "abscission",
    "bulge"
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==========================================================
# IMAGE TRANSFORM
# ==========================================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==========================================================
# LOAD MODEL
# ==========================================================

model = get_resnet50(num_classes=5)

model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))

model.to(DEVICE)
model.eval()


# ==========================================================
# IMAGE PATH
# ==========================================================

IMAGE_PATH = input("Enter image path: ").strip().strip('"')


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


print("\n========== Prediction ==========\n")

detected = False

for class_name, score in zip(CLASS_NAMES, probabilities):

    print(f"{class_name:12} : {score:.4f}")

    if score >= 0.5:
        detected = True

print("\nDetected Defects:")

for class_name, score in zip(CLASS_NAMES, probabilities):

    if score >= 0.5:
        print(f"✓ {class_name}")

if not detected:
    print("No defect detected.")

print("\n===============================")