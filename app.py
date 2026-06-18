import streamlit as st
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torchvision.transforms as transforms
import pandas as pd

from src.euclidean_model import EuclideanChestNet
from src.hyperbolic_model import HyperbolicChestNet

# GradCAM
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

# ---------------- CONFIG ----------------
st.set_page_config(page_title="Chest X-ray AI", layout="wide")

CLASS_NAMES = [
    "Atelectasis","Cardiomegaly","Effusion","Infiltration",
    "Mass","Nodule","Pneumonia","Pneumothorax",
    "Consolidation","Edema","Emphysema","Fibrosis",
    "Pleural Thickening","Hernia"
]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------- LOAD MODELS ----------------
@st.cache_resource
def load_models():
    eucl = EuclideanChestNet.load_from_checkpoint(
        "models/euclidean.ckpt", strict=False
    ).to(device).eval()

    hyper = HyperbolicChestNet.load_from_checkpoint(
        "models/hyperbolic.ckpt", strict=False
    ).to(device).eval()

    return eucl, hyper

eucl_model, hyper_model = load_models()

# ---------------- SIDEBAR ----------------
st.sidebar.title("🧩 Controls")

page = st.sidebar.radio(
    "Navigate",
    ["🔍 Inference", "📊 Evaluation Metrics"]
)

uploaded_file = st.sidebar.file_uploader("Upload X-ray", type=["jpg","png"])
threshold = st.sidebar.slider("Threshold", 0.05, 0.6, 0.2)

# ---------------- HEADER ----------------
st.title("🩺 Chest X-ray AI System")
st.subheader("Hyperbolic vs Euclidean Learning")
st.warning("⚠️ Research only — not for clinical use")

# ---------------- PREPROCESS ----------------
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

def preprocess(img):
    return transform(img).unsqueeze(0).to(device)

# ---------------- GRADCAM ----------------
def get_gradcam(model, input_tensor, original_img, probs):

    target_class = int(np.argmax(probs))
    target_layers = [model.feature_extractor.norm5]

    cam = GradCAM(model=model, target_layers=target_layers)

    targets = [ClassifierOutputTarget(target_class)]

    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0]

    img_np = np.array(original_img.resize((224,224))) / 255.0
    cam_img = show_cam_on_image(img_np, grayscale_cam, use_rgb=True)

    return cam_img, target_class

# =========================
# 🔍 PAGE 1: INFERENCE
# =========================
if page == "🔍 Inference":

    if uploaded_file:

        image = Image.open(uploaded_file).convert("RGB")
        input_tensor = preprocess(image)

        # -------- Predictions --------
        with torch.no_grad():
            eucl_probs = torch.sigmoid(eucl_model(input_tensor)).cpu().numpy()[0]
            hyper_probs = torch.sigmoid(hyper_model(input_tensor)).cpu().numpy()[0]

        ensemble = (eucl_probs + hyper_probs) / 2

        # -------- GradCAM --------
        eucl_cam, eucl_class = get_gradcam(eucl_model, input_tensor, image, eucl_probs)
        hyper_cam, hyper_class = get_gradcam(hyper_model, input_tensor, image, hyper_probs)

        # -------- VISUAL --------
        st.subheader("🔍 Visual Explanation")

        col1, col2, col3 = st.columns(3)

        col1.image(image, caption="Original", use_container_width=True)
        col2.image(eucl_cam, caption=f"Euclidean ({CLASS_NAMES[eucl_class]})", use_container_width=True)
        col3.image(hyper_cam, caption=f"Hyperbolic ({CLASS_NAMES[hyper_class]})", use_container_width=True)

        # -------- TOP 5 --------
        st.subheader("📊 Predictions")

        def plot_top5(probs, title):
            top_idx = np.argsort(probs)[-5:][::-1]
            top_probs = probs[top_idx]
            names = [CLASS_NAMES[i] for i in top_idx]

            fig, ax = plt.subplots()
            ax.barh(names[::-1], top_probs[::-1])
            ax.set_title(title)
            st.pyplot(fig)

        c1, c2 = st.columns(2)
        plot_top5(eucl_probs, "Euclidean Top 5")
        plot_top5(hyper_probs, "Hyperbolic Top 5")

        # -------- FINAL DECISION --------
        st.subheader("🎯 Final Decision")

        preds = ensemble > threshold

        if preds.sum() == 0:
            st.success("✅ No significant pathology detected (based on threshold)")
        else:
            for i, val in enumerate(ensemble):
                if val > threshold:
                    st.write(f"{CLASS_NAMES[i]}: {val:.2f}")

        # -------- MODEL BEHAVIOR --------
        st.subheader("🧠 Model Behavior")

        st.write(f"Euclidean detects: {(eucl_probs > threshold).sum()}")
        st.write(f"Hyperbolic detects: {(hyper_probs > threshold).sum()}")

        # -------- ENSEMBLE --------
        st.subheader("🤝 Ensemble Top 5")

        top_idx = np.argsort(ensemble)[-5:][::-1]
        for i in top_idx:
            st.write(f"{CLASS_NAMES[i]}: {ensemble[i]:.2f}")

        # -------- PER CLASS WINNER --------
        st.subheader("🏆 Per-Class Winner")

        winners = []
        for i in range(len(CLASS_NAMES)):
            winner = "Hyperbolic" if hyper_probs[i] > eucl_probs[i] else "Euclidean"
            winners.append((CLASS_NAMES[i], winner))

        st.table(winners)

        # -------- STABILITY --------
        st.subheader("📏 Stability Monitor")

        try:
            norm = torch.norm(hyper_model.hyperbolic_layer.weight).item()

            if norm < 50:
                st.success("🟢 Stable Representation")
            else:
                st.warning("🟡 Slightly High Norm (acceptable)")
        except:
            st.info("Stability metric not available")

# =========================
# 📊 PAGE 2: EVALUATION
# =========================
elif page == "📊 Evaluation Metrics":

    st.title("📊 Model Evaluation Dashboard")

    # 👉 Replace with your actual values
    eucl_metrics = [0.72, 0.12, 0.30]
    hyper_metrics = [0.75, 0.14, 0.36]

    df = pd.DataFrame({
        "Metric": ["AUROC", "Precision", "Recall"],
        "Euclidean": eucl_metrics,
        "Hyperbolic": hyper_metrics
    })

    st.subheader("📋 Metrics Table")
    st.table(df)

    # -------- BAR CHART --------
    st.subheader("📊 Comparison Chart")

    x = np.arange(len(df["Metric"]))

    fig, ax = plt.subplots()
    ax.bar(x - 0.2, df["Euclidean"], 0.4, label="Euclidean")
    ax.bar(x + 0.2, df["Hyperbolic"], 0.4, label="Hyperbolic")

    ax.set_xticks(x)
    ax.set_xticklabels(df["Metric"])
    ax.legend()

    st.pyplot(fig)

    # -------- INSIGHT --------
    st.subheader("🧠 Insight")

    if hyper_metrics[0] > eucl_metrics[0]:
        st.success("Hyperbolic model performs better overall (higher AUROC)")
    else:
        st.info("Euclidean model performs better")