import os
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import matplotlib.pyplot as plt

st.set_page_config(page_title="SkinAI-XAI", page_icon="🧬", layout="wide")
MODEL_PATH = "models/SkinAI_XAI_final.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
THRESHOLD = 0.30

st.markdown("""
<style>
.stApp {background:#f5f7fa}
.hero {background:linear-gradient(120deg,#102a43,#286477);padding:26px;border-radius:18px;color:white}
.hero h1 {color:white;margin:0}
.hero p {color:#e1edf2;margin-bottom:0}
.note {background:#fff7e6;border:1px solid #f0d49a;padding:14px;border-radius:12px;color:#634b1b}
.metric {background:white;border:1px solid #e4e9ef;border-radius:14px;padding:18px}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    if not os.path.isfile(MODEL_PATH):
        return None
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(1280, 1)
    state = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.to(DEVICE).eval()
    return model

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

def predict_and_gradcam(model, image):
    cache = {}
    def hook_fn(module, inputs, output):
        cache["activation"] = output
        output.register_hook(lambda grad: cache.__setitem__("gradient", grad))
    handle = model.features[8].register_forward_hook(hook_fn)
    x = transform(image).unsqueeze(0).to(DEVICE)
    model.zero_grad(set_to_none=True)
    logits = model(x)
    probability = torch.sigmoid(logits)[0,0]
    melanoma = bool(probability.detach().item() >= THRESHOLD)
    score = logits[0,0] if melanoma else -logits[0,0]
    score.backward()
    weights = cache["gradient"].mean((2,3), keepdim=True)
    cam = F.relu((weights * cache["activation"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(224,224), mode="bilinear", align_corners=False)
    cam = cam[0,0].detach().cpu().numpy()
    cam = (cam-cam.min())/(cam.max()-cam.min()+1e-8)
    handle.remove()
    model.zero_grad(set_to_none=True)
    return melanoma, float(probability.detach().cpu()), cam

def make_overlay(image, cam):
    base = np.asarray(image.resize((224,224)).convert("RGB")).astype(float)/255
    heat = plt.get_cmap("jet")(cam)[...,:3]
    return Image.fromarray((np.clip(.58*base+.42*heat,0,1)*255).astype("uint8"))

st.markdown('<div class="hero"><h1>SkinAI-XAI</h1><p>Explainable AI for dermoscopic image research</p></div>', unsafe_allow_html=True)
st.write("")
st.markdown('<div class="note"><b>Исследовательский прототип.</b> Не предназначен для диагностики, скрининга или выбора лечения. Результат не заменяет осмотр дерматолога и гистологическое исследование.</div>', unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 🧬 SkinAI-XAI")
    st.write("**Модель:** EfficientNet-B0")
    st.write("**Классы:** Melanoma / Nevus")
    st.write("**Вход:** 224 × 224 px")
    st.write("**Исследовательский порог:** 0.30")
    st.caption("Порог не является клиническим. Устройство: " + str(DEVICE))

model = load_model()
if model is None:
    st.error("Не найден файл модели.")
    st.write("Скопируйте `SkinAI_XAI_final.pth` в папку `models` проекта.")
    st.stop()

st.subheader("1. Загрузите дерматоскопическое изображение")
uploaded = st.file_uploader("Формат JPG или PNG", type=["jpg","jpeg","png"])
if uploaded:
    try:
        image = Image.open(uploaded).convert("RGB")
        col1, col2 = st.columns(2)
        with col1:
            st.image(image, caption="Исходное изображение", use_container_width=True)
        with col2:
            if st.button("Запустить анализ", type="primary", use_container_width=True):
                with st.spinner("Выполняется исследовательский анализ..."):
                    melanoma, probability, cam = predict_and_gradcam(model, image)
                st.session_state["result"] = {
                    "melanoma": melanoma, "probability": probability,
                    "cam": cam, "image": image.copy()
                }
    except Exception as exc:
        st.error(f"Не удалось обработать изображение: {exc}")

if "result" in st.session_state:
    r = st.session_state["result"]
    st.divider()
    st.subheader("2. Результат модели")
    a,b = st.columns(2)
    with a:
        st.markdown('<div class="metric">**Предсказанный класс**<h2>'+("Melanoma" if r["melanoma"] else "Nevus")+'</h2></div>', unsafe_allow_html=True)
    with b:
        st.markdown('<div class="metric">**Выход модели для Melanoma**<h2>'+f'{r["probability"]*100:.1f}%</h2><small>Не клинически откалиброванная вероятность</small></div>', unsafe_allow_html=True)
    st.write("")
    st.subheader("3. Объяснение Grad-CAM")
    x,y = st.columns(2)
    with x:
        st.image(r["cam"], caption="Grad-CAM heatmap", clamp=True, use_container_width=True)
    with y:
        st.image(make_overlay(r["image"], r["cam"]), caption="Grad-CAM overlay", use_container_width=True)
    st.caption("Grad-CAM визуализирует области, влияющие на выход модели. Это не сегментация опухоли и не доказательство клинически корректного объяснения.")

st.divider()
st.subheader("О проекте")
st.write("SkinAI-XAI — исследовательская система бинарной классификации дерматоскопических изображений меланомы и меланоцитарного невуса с использованием EfficientNet-B0 и Grad-CAM. Текущая версия не определяет гистологические подтипы меланомы.")
st.caption("SkinAI-XAI • Research prototype • Not for clinical use")
