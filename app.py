import streamlit as st
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from model_factory import get_model

try:
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    HAS_CAM=True
except Exception:
    HAS_CAM=False

CLASS_NAMES=["crack","leakage","corrosion","abscission","bulge"]
DEVICE=torch.device("cuda" if torch.cuda.is_available() else "cpu")

def reshape_transform(tensor):
    if tensor.ndim==4:
        return tensor.permute(0,3,1,2)
    if tensor.ndim!=3:
        return tensor
    b,n,c=tensor.shape
    side=int(n**0.5)
    if side*side!=n:
        return tensor
    return tensor.reshape(b,side,side,c).permute(0,3,1,2)

@st.cache_resource
def load_model(name):
    if name=="ResNet50":
        m=get_model("resnet",num_classes=5)
        w="best_model.pth"
    else:
        m=get_model("swin",num_classes=5)
        w="best_swin_model.pth"
    m.load_state_dict(torch.load(w,map_location=DEVICE))
    m.to(DEVICE).eval()
    return m

transform=transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

st.set_page_config(page_title="ConcreteVision",page_icon="🏢")
st.title("🏢 ConcreteVision")
choice=st.sidebar.radio("Model",["Swin Transformer","ResNet50"])
model=load_model(choice)

f=st.file_uploader("Upload image",type=["jpg","jpeg","png"])
if f:
    img=Image.open(f).convert("RGB")
    st.image(img,use_container_width=True)
    x=transform(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        out=model(x)
    probs=torch.sigmoid(out)[0]
    pred=int(torch.argmax(probs))
    st.success(f"Prediction: {CLASS_NAMES[pred]}")
    for c,p in zip(CLASS_NAMES,probs):
        st.write(f"{c}: {p.item()*100:.2f}%")

    if HAS_CAM:
        try:
            rgb=np.array(img.resize((224,224))).astype("float32")/255.0
            if choice=="ResNet50":
                cam=GradCAM(model=model,target_layers=[model.layer4[-1]])
            else:
                cam=GradCAM(model=model,
                            target_layers=[model.layers[-1].blocks[-1].norm1],
                            reshape_transform=reshape_transform)
            gray=cam(input_tensor=x,targets=[ClassifierOutputTarget(pred)])[0]
            vis=show_cam_on_image(rgb,gray,use_rgb=True)
            st.subheader("Grad-CAM")
            st.image(vis,use_container_width=True)
        except Exception as e:
            st.warning(f"Prediction succeeded, but Grad-CAM could not be generated: {e}")
