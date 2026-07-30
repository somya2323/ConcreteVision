"""
gradcam.py

Generate Grad-CAM visualizations for
ResNet50 and Swin Transformer.

Author: Somya Raj
"""

# ==========================================================
# IMPORTS
# ==========================================================

import os
import argparse
import cv2
import numpy as np
import torch

from PIL import Image

from torchvision import transforms

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

from models.models import (
    get_resnet50,
    get_swin_model,
)

from config import (
    CHECKPOINT_DIR,
    IMAGE_SIZE,
    NUM_CLASSES,
)

# ==========================================================
# ARGUMENTS
# ==========================================================

parser = argparse.ArgumentParser(
    description="Generate Grad-CAM"
)

parser.add_argument(
    "--model",
    choices=["resnet", "swin"],
    required=True,
)

parser.add_argument(
    "--image",
    type=str,
    required=True,
)

args = parser.parse_args()

MODEL_TYPE = args.model
IMAGE_PATH = args.image

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("=" * 60)
print(f"Model : {MODEL_TYPE.upper()}")
print(f"Device: {device}")
print("=" * 60)

# ==========================================================
# LOAD MODEL
# ==========================================================

if MODEL_TYPE == "resnet":

    model = get_resnet50(
        num_classes=NUM_CLASSES
    )

    checkpoint = os.path.join(
        CHECKPOINT_DIR,
        "best_resnet50.pth"
    )

    target_layers = [
        model.layer4[-1]
    ]

elif MODEL_TYPE == "swin":

    model = get_swin_model(
        num_classes=NUM_CLASSES
    )

    checkpoint = os.path.join(
        CHECKPOINT_DIR,
        "best_swin.pth"
    )

    target_layers = [
        model.layers[-1].blocks[-1].norm2
    ]

else:
    raise ValueError("Invalid model.")

model.load_state_dict(
    torch.load(
        checkpoint,
        map_location=device
    )
)

model.to(device)
model.eval()

print("Model loaded successfully.")
# ==========================================================
# IMAGE PREPROCESSING
# ==========================================================

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

if not os.path.exists(IMAGE_PATH):
    raise FileNotFoundError(
        f"Image not found:\n{IMAGE_PATH}"
    )

# Load image
image = Image.open(IMAGE_PATH).convert("RGB")

# Keep original image for visualization
rgb_image = np.array(image)

# Resize for visualization
rgb_image = cv2.resize(
    rgb_image,
    (IMAGE_SIZE, IMAGE_SIZE)
)

# Convert to float
rgb_image = rgb_image.astype(np.float32) / 255.0

# Prepare tensor
input_tensor = transform(image)

input_tensor = input_tensor.unsqueeze(0)

input_tensor = input_tensor.to(device)

print("Image loaded successfully.")

# ==========================================================
# FORWARD PASS
# ==========================================================

with torch.no_grad():

    outputs = model(input_tensor)

    probabilities = torch.sigmoid(outputs)

    probabilities = probabilities.squeeze().cpu().numpy()

CLASS_NAMES = [
    "crack",
    "leakage",
    "corrosion",
    "abscission",
    "bulge",
]

print("\nPredictions")
print("=" * 60)

for i, prob in enumerate(probabilities):

    print(
        f"{CLASS_NAMES[i]:<12}"
        f"{prob*100:.2f}%"
    )

# Select class with highest confidence
target_class = np.argmax(probabilities)

print("\nTarget Class :", CLASS_NAMES[target_class])
# ==========================================================
# GENERATE GRAD-CAM
# ==========================================================

cam = GradCAM(
    model=model,
    target_layers=target_layers
)

# Generate heatmap
grayscale_cam = cam(
    input_tensor=input_tensor
)

grayscale_cam = grayscale_cam[0]

# Overlay heatmap on original image
visualization = show_cam_on_image(
    rgb_image,
    grayscale_cam,
    use_rgb=True
)

print("Grad-CAM generated successfully.")

# ==========================================================
# CREATE OUTPUT DIRECTORY
# ==========================================================

OUTPUT_DIR = os.path.join(
    "outputs",
    "gradcam"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

# ==========================================================
# SAVE IMAGE
# ==========================================================

image_name = os.path.splitext(
    os.path.basename(IMAGE_PATH)
)[0]

save_path = os.path.join(
    OUTPUT_DIR,
    f"{MODEL_TYPE}_{image_name}_gradcam.jpg"
)

cv2.imwrite(
    save_path,
    cv2.cvtColor(
        visualization,
        cv2.COLOR_RGB2BGR
    )
)

print(f"\nGrad-CAM saved to:\n{save_path}")
# ==========================================================
# ADD PREDICTION TEXT
# ==========================================================

confidence = probabilities[target_class] * 100

cv2.putText(
    visualization,
    f"{CLASS_NAMES[target_class]} : {confidence:.2f}%",
    (10, 30),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    (255, 255, 255),
    2,
)

# Save again with prediction text
cv2.imwrite(
    save_path,
    cv2.cvtColor(
        visualization,
        cv2.COLOR_RGB2BGR
    )
)

# ==========================================================
# FINAL OUTPUT
# ==========================================================

print("\n" + "=" * 60)
print("GRAD-CAM COMPLETED SUCCESSFULLY")
print("=" * 60)

print(f"Model          : {MODEL_TYPE.upper()}")
print(f"Predicted Class: {CLASS_NAMES[target_class]}")
print(f"Confidence     : {confidence:.2f}%")
print(f"Saved Image    : {save_path}")

print("=" * 60)