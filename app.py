import os
import urllib.request
import numpy as np
import segmentation_models_pytorch as smp
import streamlit as st
import torch
from PIL import Image

st.set_page_config(page_title="SurfaceGuard Defect Segmentation", layout="wide")
st.title("SurfaceGuard: Industrial Steel Defect Segmentation")
st.caption("Ensemble: EfficientNet-B3 (0.6) + ConvNeXt-Tiny (0.4) U-Net with 4-way Flip TTA")

EFFB3_URL = "https://github.com/24f2006172/dlgenai/releases/download/v1.0-weights/effb3_best.pth"
CNXT_URL = "https://github.com/24f2006172/dlgenai/releases/download/v1.0-weights/cnxt_best.pth"

COLORS = {
    0: ("defect_a", (255, 80, 80)),
    1: ("defect_b", (165, 82, 42)),
    2: ("defect_c", (80, 200, 120)),
    3: ("defect_d", (0, 210, 255)),
}


@st.cache_resource
def load_models():
    os.makedirs("weights", exist_ok=True)
    effb3_path = "weights/effb3_best.pth"
    cnxt_path = "weights/cnxt_best.pth"

    if not os.path.exists(effb3_path):
        urllib.request.urlretrieve(EFFB3_URL, effb3_path)
    if not os.path.exists(cnxt_path):
        urllib.request.urlretrieve(CNXT_URL, cnxt_path)

    m_eff = smp.Unet(encoder_name="efficientnet-b3", encoder_weights=None, in_channels=3, classes=4)
    m_eff.load_state_dict(torch.load(effb3_path, map_location="cpu"))
    m_eff.eval()

    m_cnxt = smp.Unet(encoder_name="tu-convnext_tiny", encoder_weights=None, in_channels=3, classes=4)
    m_cnxt.load_state_dict(torch.load(cnxt_path, map_location="cpu"))
    m_cnxt.eval()

    return m_eff, m_cnxt


def preprocess(img_rgb):
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    x = (img_rgb.astype(np.float32) / 255.0 - mean) / std
    return torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0)


def predict_tta(model, x):
    probs = torch.sigmoid(model(x))
    probs += torch.flip(torch.sigmoid(model(torch.flip(x, [3]))), [3])
    probs += torch.flip(torch.sigmoid(model(torch.flip(x, [2]))), [2])
    probs += torch.flip(torch.sigmoid(model(torch.flip(x, [2, 3]))), [2, 3])
    return probs / 4.0


m_eff, m_cnxt = load_models()

thresh = st.sidebar.slider("Probability Threshold", 0.10, 0.80, 0.20, 0.05)
min_area = st.sidebar.number_input("Minimum Defect Area (pixels)", 0, 1000, 200, 50)

uploaded = st.file_uploader("Upload a 128 × 800 steel strip image", type=["jpg", "jpeg", "png"])

if uploaded:
    img = np.array(Image.open(uploaded).convert("RGB"))
    h, w, _ = img.shape
    pad_h = (32 - h % 32) % 32
    pad_w = (32 - w % 32) % 32
    padded = np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")

    x = preprocess(padded)
    with torch.no_grad():
        probs = 0.6 * predict_tta(m_eff, x) + 0.4 * predict_tta(m_cnxt, x)
    probs = probs[0, :, :h, :w].numpy()

    overlay = img.copy()
    summary = []
    for cls_idx, (name, color) in COLORS.items():
        mask = (probs[cls_idx] > thresh).astype(np.uint8)
        area = int(mask.sum())
        if area >= min_area:
            overlay[mask == 1] = (0.5 * overlay[mask == 1] + 0.5 * np.array(color)).astype(np.uint8)
            summary.append({"Defect Class": name, "Predicted Area (px)": area, "Max Confidence": f"{probs[cls_idx].max():.3f}"})
        else:
            summary.append({"Defect Class": name, "Predicted Area (px)": 0, "Max Confidence": f"{probs[cls_idx].max():.3f}"})

    st.subheader("Original Strip")
    st.image(img, use_container_width=True)
    st.subheader("Predicted Defect Overlay")
    st.image(overlay, use_container_width=True)
    st.table(summary)
