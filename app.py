import os
import time
import cv2
import timm
import torch
import numpy as np
import pandas as pd
import streamlit as st
import torch.nn as nn

from PIL import Image

from torchvision import transforms
from torchvision.models import (
    resnet50,
    ResNet50_Weights
)

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from huggingface_hub import hf_hub_download


# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(
    page_title="ConcreteVision",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================================
# CUSTOM STYLES
# ==========================================================

st.markdown("""
<style>
    .main-header {
        font-size: 2.4rem;
        font-weight: 800;
        margin-bottom: 0;
    }
    .sub-header {
        color: #6b7280;
        font-size: 1.05rem;
        margin-top: 0.25rem;
    }
    .metric-card {
        background: #f8fafc;
        border: 1px solid #e5e7eb;
        border-radius: 12px;
        padding: 16px 18px;
        margin-bottom: 10px;
    }
    .defect-pill {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.85rem;
        margin: 3px 6px 3px 0;
    }
    .pill-detected {
        background: #fee2e2;
        color: #991b1b;
    }
    .pill-clear {
        background: #dcfce7;
        color: #166534;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.4rem;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================================
# CONSTANTS
# ==========================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

IMAGE_SIZE = 224
NUM_CLASSES = 5

CLASS_NAMES = [
    "crack",
    "leakage",
    "corrosion",
    "abscission",
    "bulge"
]

CLASS_EMOJI = {
    "crack": "🧱",
    "leakage": "💧",
    "corrosion": "🦠",
    "abscission": "🪨",
    "bulge": "📈"
}

OUTPUT_DIR = "outputs"
GRADCAM_DIR = os.path.join(OUTPUT_DIR, "gradcam")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(GRADCAM_DIR, exist_ok=True)

# ==========================================================
# HUGGING FACE HUB CHECKPOINTS
# ==========================================================

REPO_ID = "somya2323/ConcreteVision-Models"


def get_checkpoint(model_name):
    filename = {
        "resnet": "best_resnet50.pth",
        "swin": "best_swin_model.pth"
    }[model_name]

    return hf_hub_download(
        repo_id=REPO_ID,
        filename=filename
    )


MODEL_CHECKPOINT_KEYS = {
    "ResNet50": "resnet",
    "Swin Transformer": "swin"
}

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
# MODEL DEFINITIONS
# ==========================================================

def get_resnet50():

    model = resnet50(
        weights=ResNet50_Weights.DEFAULT
    )

    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(
            model.fc.in_features,
            NUM_CLASSES
        )
    )

    return model


def get_swin():

    model = timm.create_model(
        "swin_tiny_patch4_window7_224",
        pretrained=False,
        num_classes=NUM_CLASSES
    )

    return model


MODEL_BUILDERS = {
    "ResNet50": get_resnet50,
    "Swin Transformer": get_swin
}

# ==========================================================
# LOAD MODEL (cached per model name, with graceful failure)
# ==========================================================

@st.cache_resource(show_spinner=False)
def load_model(model_name):

    try:
        checkpoint = get_checkpoint(MODEL_CHECKPOINT_KEYS[model_name])
    except Exception as exc:
        return None, f"Failed to download checkpoint for {model_name} from `{REPO_ID}`: {exc}"

    model = MODEL_BUILDERS[model_name]()

    try:
        state_dict = torch.load(checkpoint, map_location=DEVICE)
        model.load_state_dict(state_dict)
    except Exception as exc:
        return None, f"Failed to load `{checkpoint}`: {exc}"

    model.to(DEVICE)
    model.eval()

    return model, None


# ==========================================================
# PREDICTION (shared code path for ResNet50 and Swin)
# ==========================================================

def preprocess(image):
    tensor = transform(image.convert("RGB"))
    return tensor.unsqueeze(0).to(DEVICE)


def predict(model, input_tensor):
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.sigmoid(outputs)
    return probabilities.cpu().numpy()[0]


# ==========================================================
# GRAD-CAM (correct target layer + reshape_transform per architecture)
# ==========================================================

def swin_reshape_transform(tensor, height=7, width=7):
    """
    timm's Swin blocks output tokens shaped (B, H*W, C).
    Grad-CAM needs a spatial (B, C, H, W) tensor, so we reshape
    and permute the token sequence back into a feature map.
    """
    result = tensor.reshape(tensor.size(0), height, width, tensor.size(2))
    result = result.transpose(2, 3).transpose(1, 2)
    return result


def get_target_layers(model, model_name):
    if model_name == "ResNet50":
        return [model.layer4[-1]], None
    else:
        # Last Swin block's second norm, right before it's fed onward.
        # A reshape_transform is required because Swin's internal
        # representation is token-sequenced, not a spatial CNN map.
        return [model.layers[-1].blocks[-1].norm2], swin_reshape_transform



def compute_gradcam(model, model_name, image, input_tensor):
    target_layers, reshape_transform = get_target_layers(model, model_name)

    cam = GradCAM(
        model=model,
        target_layers=target_layers,
        reshape_transform=reshape_transform
    )

    with torch.no_grad():
        output = model(input_tensor)

    target_class = int(torch.argmax(output, dim=1).item())
    targets = [ClassifierOutputTarget(target_class)]

    grayscale_cam = cam(
        input_tensor=input_tensor,
        targets=targets
    )[0]

    rgb_image = image.resize((IMAGE_SIZE, IMAGE_SIZE))
    rgb_image = np.array(rgb_image).astype(np.float32) / 255.0

    gradcam_image = show_cam_on_image(
        rgb_image,
        grayscale_cam,
        use_rgb=True
    )

    return gradcam_image



def build_report(model_name, inference_time, threshold, sorted_predictions, detected):
    report = f"""ConcreteVision Prediction Report
================================

Model: {model_name}
Inference Time: {inference_time:.3f} sec
Confidence Threshold: {threshold:.2f}

Prediction Probabilities
------------------------
"""
    for defect, probability in sorted_predictions:
        report += f"{defect.capitalize():12s}{float(probability) * 100:.2f}%\n"

    report += "\nDetected Defects\n----------------\n"

    if len(detected) == 0:
        report += "None"
    else:
        for defect, confidence in detected:
            report += f"{defect.capitalize()} ({confidence * 100:.2f}%)\n"

    return report


# ==========================================================
# SESSION STATE INIT
# ==========================================================

if "results" not in st.session_state:
    st.session_state.results = None

if "compare_results" not in st.session_state:
    st.session_state.compare_results = None

if "last_upload_id" not in st.session_state:
    st.session_state.last_upload_id = None


# ==========================================================
# HEADER
# ==========================================================

st.markdown('<p class="main-header">🏢 ConcreteVision</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">Building surface defect detection with ResNet50 '
    'and Swin Transformer, plus Grad-CAM explainability.</p>',
    unsafe_allow_html=True
)

st.markdown("---")

# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.header("⚙️ Settings")

COMPARE_MODE = st.sidebar.checkbox(
    "🔀 Compare ResNet50 vs Swin",
    value=False,
    help="Run both models on the same image and compare predictions side by side."
)

MODEL_TYPE = st.sidebar.selectbox(
    "Select Model",
    ["ResNet50", "Swin Transformer"],
    disabled=COMPARE_MODE
)

CONFIDENCE_THRESHOLD = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.10,
    max_value=1.00,
    value=0.50,
    step=0.05,
    help="Defects at or above this confidence are flagged as detected. "
         "Adjusting this does not require re-running the model."
)

st.sidebar.markdown("---")
st.sidebar.subheader("System")
st.sidebar.success(f"Running on: **{str(DEVICE).upper()}**")

model_info = {
    "ResNet50": "• CNN architecture\n\n• Fast inference\n\n• Lightweight",
    "Swin Transformer": "• Vision Transformer\n\n• Shifted window attention\n\n• Higher representation capacity"
}

if COMPARE_MODE:
    st.sidebar.info("Comparison mode: both models will run on the uploaded image.")
else:
    st.sidebar.info(model_info[MODEL_TYPE])

# ==========================================================
# IMAGE UPLOAD
# ==========================================================

uploaded_file = st.file_uploader(
    "📤 Upload Building Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is None:
    st.info("Upload an image to begin prediction.")
    st.stop()

# Reset stored results if a new file is uploaded
if st.session_state.last_upload_id != uploaded_file.file_id:
    st.session_state.last_upload_id = uploaded_file.file_id
    st.session_state.results = None
    st.session_state.compare_results = None

image = Image.open(uploaded_file).convert("RGB")

# ==========================================================
# IMAGE + CONFIG PREVIEW
# ==========================================================

left_col, right_col = st.columns([1, 1])

with left_col:
    st.subheader("Uploaded Image")
    st.image(image, use_container_width=True)

with right_col:
    st.subheader("Run Configuration")

    st.markdown(
        f"""
        <div class="metric-card">
        <b>Mode:</b> {"Comparison (ResNet50 + Swin)" if COMPARE_MODE else MODEL_TYPE}<br>
        <b>Confidence Threshold:</b> {CONFIDENCE_THRESHOLD:.2f}<br>
        <b>Image Size:</b> {IMAGE_SIZE} × {IMAGE_SIZE}<br>
        <b>Device:</b> {str(DEVICE).upper()}
        </div>
        """,
        unsafe_allow_html=True
    )

    predict_button = st.button(
        "🚀 Predict Defects",
        use_container_width=True,
        type="primary"
    )

# ==========================================================
# RUN INFERENCE (single model)
# ==========================================================

def run_single_model(model_name, image):
    model, error = load_model(model_name)

    if error:
        st.error(f"❌ Could not load {model_name}: {error}")
        return None

    input_tensor = preprocess(image)

    start_time = time.time()
    probabilities = predict(model, input_tensor)
    inference_time = time.time() - start_time

    gradcam_image = compute_gradcam(model, model_name, image, input_tensor)

    return {
        "model_name": model_name,
        "probabilities": probabilities,
        "inference_time": inference_time,
        "gradcam_image": gradcam_image
    }


if predict_button:
    if COMPARE_MODE:
        st.session_state.results = None
        with st.spinner("Running both models..."):
            resnet_result = run_single_model("ResNet50", image)
            swin_result = run_single_model("Swin Transformer", image)
        if resnet_result and swin_result:
            st.session_state.compare_results = {
                "ResNet50": resnet_result,
                "Swin Transformer": swin_result
            }
    else:
        st.session_state.compare_results = None
        with st.spinner(f"Analyzing image with {MODEL_TYPE}..."):
            result = run_single_model(MODEL_TYPE, image)
        if result:
            st.session_state.results = result


# ==========================================================
# HELPER: RENDER DASHBOARD FOR ONE MODEL'S RESULT
# ==========================================================

def render_dashboard(result, threshold):
    sorted_predictions = sorted(
        zip(CLASS_NAMES, result["probabilities"]),
        key=lambda x: float(x[1]),
        reverse=True
    )

    detected = [
        (name, float(prob))
        for name, prob in sorted_predictions
        if float(prob) >= threshold
    ]

    dashboard_left, dashboard_right = st.columns([2, 1])

    with dashboard_left:
        st.subheader("Prediction Confidence")
        for class_name, probability in sorted_predictions:
            confidence = float(probability)
            emoji = CLASS_EMOJI.get(class_name, "")
            st.write(f"{emoji} **{class_name.capitalize()}**")
            st.progress(confidence, text=f"{confidence * 100:.2f}%")

    with dashboard_right:
        st.subheader("Summary")
        st.metric("Model", result["model_name"])
        st.metric("Inference Time", f"{result['inference_time']:.3f} sec")
        st.metric("Detected Defects", len(detected))

        st.markdown("---")

        if len(detected) == 0:
            st.markdown(
                '<span class="defect-pill pill-clear">✅ No defects detected</span>',
                unsafe_allow_html=True
            )
        else:
            pills = "".join(
                f'<span class="defect-pill pill-detected">⚠️ {d.capitalize()} '
                f'({c * 100:.1f}%)</span>'
                for d, c in detected
            )
            st.markdown(pills, unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("Prediction Probabilities")

    table = pd.DataFrame({
        "Defect": [item[0].capitalize() for item in sorted_predictions],
        "Confidence (%)": [round(float(item[1]) * 100, 2) for item in sorted_predictions]
    })

    st.dataframe(table, use_container_width=True, hide_index=True)

    return sorted_predictions, detected


# ==========================================================
# RENDER: SINGLE MODEL RESULTS
# ==========================================================

if st.session_state.results is not None:
    result = st.session_state.results

    st.markdown("---")

    tab_dashboard, tab_gradcam, tab_report = st.tabs(
        ["📊 Dashboard", "🔍 Grad-CAM Explainability", "📄 Report & Downloads"]
    )

    with tab_dashboard:
        sorted_predictions, detected = render_dashboard(result, CONFIDENCE_THRESHOLD)

    with tab_gradcam:
        st.subheader(f"Explainable AI — {result['model_name']}")
        grad_left, grad_right = st.columns(2)

        with grad_left:
            st.image(image, caption="Original Image", use_container_width=True)

        with grad_right:
            st.image(result["gradcam_image"], caption="Grad-CAM Heatmap", use_container_width=True)

        gradcam_path = os.path.join(GRADCAM_DIR, "gradcam.jpg")
        cv2.imwrite(
            gradcam_path,
            cv2.cvtColor(result["gradcam_image"], cv2.COLOR_RGB2BGR)
        )

    with tab_report:
        report = build_report(
            result["model_name"],
            result["inference_time"],
            CONFIDENCE_THRESHOLD,
            sorted_predictions,
            detected
        )

        st.text(report)

        download1, download2 = st.columns(2)

        with download1:
            with open(gradcam_path, "rb") as file:
                st.download_button(
                    label="📥 Download Grad-CAM",
                    data=file,
                    file_name="gradcam.jpg",
                    mime="image/jpeg",
                    use_container_width=True
                )

        with download2:
            st.download_button(
                label="📄 Download Prediction Report",
                data=report,
                file_name="prediction_report.txt",
                mime="text/plain",
                use_container_width=True
            )

    st.success("✅ Analysis Completed Successfully")

# ==========================================================
# RENDER: COMPARISON RESULTS (ResNet50 vs Swin)
# ==========================================================

elif st.session_state.compare_results is not None:
    results = st.session_state.compare_results

    st.markdown("---")

    tab_dashboard, tab_gradcam, tab_report = st.tabs(
        ["📊 Side-by-Side Dashboard", "🔍 Grad-CAM Comparison", "📄 Report & Downloads"]
    )

    with tab_dashboard:
        col_a, col_b = st.columns(2)

        summary = {}

        for col, model_name in zip([col_a, col_b], ["ResNet50", "Swin Transformer"]):
            with col:
                st.subheader(model_name)
                r = results[model_name]
                sorted_predictions = sorted(
                    zip(CLASS_NAMES, r["probabilities"]),
                    key=lambda x: float(x[1]),
                    reverse=True
                )
                detected = [
                    (n, float(p)) for n, p in sorted_predictions
                    if float(p) >= CONFIDENCE_THRESHOLD
                ]
                summary[model_name] = (sorted_predictions, detected)

                st.metric("Inference Time", f"{r['inference_time']:.3f} sec")
                st.metric("Detected Defects", len(detected))

                for class_name, probability in sorted_predictions:
                    confidence = float(probability)
                    emoji = CLASS_EMOJI.get(class_name, "")
                    st.write(f"{emoji} **{class_name.capitalize()}**")
                    st.progress(confidence, text=f"{confidence * 100:.2f}%")

        st.markdown("---")
        st.subheader("Combined Comparison Table")

        combined = pd.DataFrame({"Defect": [c.capitalize() for c in CLASS_NAMES]})
        for model_name in ["ResNet50", "Swin Transformer"]:
            probs = results[model_name]["probabilities"]
            combined[f"{model_name} (%)"] = [round(float(p) * 100, 2) for p in probs]

        st.dataframe(combined, use_container_width=True, hide_index=True)
        st.bar_chart(combined.set_index("Defect"))

    with tab_gradcam:
        col_a, col_b = st.columns(2)
        gradcam_paths = {}

        for col, model_name in zip([col_a, col_b], ["ResNet50", "Swin Transformer"]):
            with col:
                st.subheader(model_name)
                st.image(image, caption="Original Image", use_container_width=True)
                st.image(
                    results[model_name]["gradcam_image"],
                    caption=f"{model_name} Grad-CAM",
                    use_container_width=True
                )
                path = os.path.join(GRADCAM_DIR, f"gradcam_{model_name.replace(' ', '_').lower()}.jpg")
                cv2.imwrite(path, cv2.cvtColor(results[model_name]["gradcam_image"], cv2.COLOR_RGB2BGR))
                gradcam_paths[model_name] = path

    with tab_report:
        full_report = ""
        for model_name in ["ResNet50", "Swin Transformer"]:
            r = results[model_name]
            sorted_predictions, detected = summary[model_name]
            full_report += build_report(
                model_name, r["inference_time"], CONFIDENCE_THRESHOLD, sorted_predictions, detected
            )
            full_report += "\n\n"

        st.text(full_report)

        dl_cols = st.columns(3)

        with dl_cols[0]:
            with open(gradcam_paths["ResNet50"], "rb") as file:
                st.download_button(
                    "📥 ResNet50 Grad-CAM",
                    data=file,
                    file_name="gradcam_resnet50.jpg",
                    mime="image/jpeg",
                    use_container_width=True
                )

        with dl_cols[1]:
            with open(gradcam_paths["Swin Transformer"], "rb") as file:
                st.download_button(
                    "📥 Swin Grad-CAM",
                    data=file,
                    file_name="gradcam_swin.jpg",
                    mime="image/jpeg",
                    use_container_width=True
                )

        with dl_cols[2]:
            st.download_button(
                "📄 Combined Report",
                data=full_report,
                file_name="comparison_report.txt",
                mime="text/plain",
                use_container_width=True
            )

    st.success("✅ Comparison Completed Successfully")

else:
    st.markdown("---")
    st.info("Configure your settings above, then click **🚀 Predict Defects** to run inference.")
