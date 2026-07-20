import streamlit as st
import torch
import numpy as np
import cv2
from PIL import Image
from torchvision import transforms

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from models import get_resnet50


# -----------------------------
# CONFIG
# -----------------------------

CLASS_NAMES = [
    "crack",
    "leakage",
    "corrosion",
    "abscission",
    "bulge"
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = "best_model.pth"


# -----------------------------
# LOAD MODEL
# -----------------------------

@st.cache_resource
def load_model():
    model = get_resnet50(num_classes=5)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model

model = load_model()


# -----------------------------
# IMAGE TRANSFORM
# -----------------------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225]
    )
])


# -----------------------------
# UI
# -----------------------------

st.title("🏢 ConcreteVision")
st.subheader("Explainable Building Surface Defect Detection")

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg","jpeg","png"]
)


if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image", use_container_width=True)

    input_tensor = transform(image).unsqueeze(0).to(DEVICE)

    # -------------------------
    # Prediction
    # -------------------------

    with torch.no_grad():
        output = model(input_tensor)

    probs = torch.sigmoid(output)[0]

    predicted = torch.argmax(probs).item()

    st.success(f"Predicted Defect: {CLASS_NAMES[predicted]}")

    st.write("### Confidence Scores")

    for cls, prob in zip(CLASS_NAMES, probs):
        st.write(f"**{cls}** : {prob.item()*100:.2f}%")

    # -------------------------
    # Grad-CAM
    # -------------------------

    target_layers = [model.layer4[-1]]

    cam = GradCAM(
        model=model,
        target_layers=target_layers
    )

    rgb_image = image.resize((224,224))
    rgb_image = np.array(rgb_image).astype(np.float32)/255

    grayscale_cam = cam(
        input_tensor=input_tensor,
        targets=[ClassifierOutputTarget(predicted)]
    )[0]

    visualization = show_cam_on_image(
        rgb_image,
        grayscale_cam,
        use_rgb=True
    )

    st.write("## Grad-CAM")

    st.image(
        visualization,
        caption="Model Attention Heatmap",
        use_container_width=True
    )