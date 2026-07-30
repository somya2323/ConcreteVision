import os
import argparse
import torch
import torch.nn as nn
import timm
from PIL import Image
from torchvision import transforms
from torchvision.models import resnet50, ResNet50_Weights

# ==========================================================
# CONFIG
# ==========================================================

IMAGE_SIZE = 224

CLASS_NAMES = [
    "crack",
    "leakage",
    "corrosion",
    "abscission",
    "bulge",
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================================
# ARGUMENTS
# ==========================================================

parser = argparse.ArgumentParser(description="ConcreteVision Prediction")

parser.add_argument(
    "--model",
    choices=["resnet", "swin"],
    required=True,
    help="Choose model"
)

parser.add_argument(
    "--image",
    required=True,
    help="Path to image"
)

args = parser.parse_args()

MODEL_TYPE = args.model
IMAGE_PATH = args.image

# ==========================================================
# MODEL DEFINITIONS
# ==========================================================

def get_resnet50(num_classes=5):

    model = resnet50(weights=ResNet50_Weights.DEFAULT)

    in_features = model.fc.in_features

    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, num_classes)
    )

    return model


def get_swin_model(num_classes=5):

    model = timm.create_model(
        "swin_tiny_patch4_window7_224",
        pretrained=False,
        num_classes=num_classes
    )

    return model

# ==========================================================
# LOAD MODEL
# ==========================================================

print("=" * 60)
print(f"Model : {MODEL_TYPE.upper()}")
print(f"Device: {DEVICE}")
print("=" * 60)

if MODEL_TYPE == "resnet":

    model = get_resnet50()

    checkpoint = torch.load(
        "outputs/checkpoints/best_resnet50.pth",
        map_location=DEVICE
    )

else:

    model = get_swin_model()

    checkpoint = torch.load(
        "outputs/checkpoints/best_swin.pth",
        map_location=DEVICE
    )

model.load_state_dict(checkpoint)
model.to(DEVICE)
model.eval()

print("Model loaded successfully.")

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
# LOAD IMAGE
# ==========================================================

if not os.path.exists(IMAGE_PATH):
    raise FileNotFoundError(f"Image not found:\n{IMAGE_PATH}")

image = Image.open(IMAGE_PATH).convert("RGB")

input_tensor = transform(image)
input_tensor = input_tensor.unsqueeze(0).to(DEVICE)

print("Image loaded successfully.")

# ==========================================================
# PREDICTION
# ==========================================================

with torch.no_grad():

    outputs = model(input_tensor)

    probabilities = torch.sigmoid(outputs)

probabilities = probabilities.cpu().numpy()[0]

# ==========================================================
# DISPLAY RESULTS
# ==========================================================

THRESHOLD = 0.50

print("\n" + "=" * 60)
print("PREDICTIONS")
print("=" * 60)

detected = []

for class_name, probability in zip(CLASS_NAMES, probabilities):

    confidence = probability * 100

    print(f"{class_name:<12} {confidence:.2f}%")

    if probability >= THRESHOLD:
        detected.append((class_name, confidence))

print("\n" + "=" * 60)
print("DETECTED DEFECTS")
print("=" * 60)

if len(detected) == 0:

    print("No defects detected.")

else:

    for defect, confidence in detected:
        print(f"✓ {defect:<12} {confidence:.2f}%")

# ==========================================================
# SAVE RESULTS
# ==========================================================

os.makedirs("outputs/predictions", exist_ok=True)

image_name = os.path.splitext(
    os.path.basename(IMAGE_PATH)
)[0]

save_path = os.path.join(
    "outputs",
    "predictions",
    f"{MODEL_TYPE}_{image_name}.txt"
)

with open(save_path, "w") as f:

    f.write("=" * 60 + "\n")
    f.write("ConcreteVision Prediction\n")
    f.write("=" * 60 + "\n\n")

    f.write(f"Model : {MODEL_TYPE.upper()}\n")
    f.write(f"Image : {IMAGE_PATH}\n\n")

    f.write("Class Probabilities\n")
    f.write("-" * 60 + "\n")

    for class_name, probability in zip(CLASS_NAMES, probabilities):
        f.write(f"{class_name:<12} {probability*100:.2f}%\n")

    f.write("\nDetected Defects\n")
    f.write("-" * 60 + "\n")

    if len(detected) == 0:
        f.write("No defects detected.\n")
    else:
        for defect, confidence in detected:
            f.write(f"{defect:<12} {confidence:.2f}%\n")

print("\n" + "=" * 60)
print("PREDICTION COMPLETED SUCCESSFULLY")
print("=" * 60)
print(f"Model   : {MODEL_TYPE.upper()}")
print(f"Image   : {IMAGE_PATH}")
print(f"Results : {save_path}")
print("=" * 60)