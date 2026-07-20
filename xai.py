"""
xai.py

Generate Grad-CAM visualization for ResNet50 predictions.

Author: Somya Raj
"""

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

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
# LOAD MODEL
# ==========================================================

model = get_resnet50(num_classes=5)

model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))

model.to(DEVICE)
model.eval()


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
# IMAGE PATH
# ==========================================================

IMAGE_PATH = input("Enter image path: ").strip().strip('"').strip("'")


# ==========================================================
# LOAD IMAGE
# ==========================================================

pil_image = Image.open(IMAGE_PATH).convert("RGB")

rgb_image = pil_image.resize((224, 224))
rgb_image = np.array(rgb_image).astype(np.float32) / 255.0

input_tensor = transform(pil_image).unsqueeze(0).to(DEVICE)


# ==========================================================
# PREDICTION
# ==========================================================

with torch.no_grad():
    output = model(input_tensor)

probabilities = torch.sigmoid(output)[0]

predicted_class = torch.argmax(probabilities).item()

print("\nPredicted Class:", CLASS_NAMES[predicted_class])
print("Confidence:", probabilities[predicted_class].item())


# ==========================================================
# GRAD-CAM
# ==========================================================

target_layers = [model.layer4[-1]]

cam = GradCAM(
    model=model,
    target_layers=target_layers
)

targets = [ClassifierOutputTarget(predicted_class)]

grayscale_cam = cam(
    input_tensor=input_tensor,
    targets=targets
)[0]

visualization = show_cam_on_image(
    rgb_image,
    grayscale_cam,
    use_rgb=True
)

cv2.imwrite(
    "gradcam_result.jpg",
    cv2.cvtColor(visualization, cv2.COLOR_RGB2BGR)
)

print("\nGrad-CAM saved as gradcam_result.jpg")