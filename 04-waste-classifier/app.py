"""Waste classifier demo: one photo in, the recycling class and a heatmap out."""
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

HERE = Path(__file__).parent
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)   # same numbers as in training
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
CODE = "https://github.com/Hemasri-1239321/ai-projects/tree/main/04-waste-classifier"

# Photos from the test set, so the model never saw them in training
SAMPLES = {
    "Can": "sample_can.jpg",
    "Glass bottle": "sample_glass.jpg",
    "Cardboard": "sample_cardboard.jpg",
    "Envelope": "sample_paper.jpg",
    "Water bottle": "sample_plastic.jpg",
    "Wrapper": "sample_trash.jpg",
    "A tricky one": "sample_tricky.jpg",
}


@st.cache_resource
def load_model():
    return ort.InferenceSession(str(HERE / "waste_model.onnx"), providers=["CPUExecutionProvider"])


def model_view(photo):
    """The 224 x 224 square the model sees: shorter side to 256, then cut the centre."""
    w, h = photo.size
    if w < h:
        photo = photo.resize((256, int(256 * h / w)), Image.BILINEAR)
    else:
        photo = photo.resize((int(256 * w / h), 256), Image.BILINEAR)
    left, top = round((photo.width - 224) / 2), round((photo.height - 224) / 2)
    return photo.crop((left, top, left + 224, top + 224))


def predict(photo):
    """Returns the chance of each class and a 7 x 7 heatmap for the winning class."""
    x = (np.asarray(model_view(photo), dtype=np.float32) / 255 - MEAN) / STD
    x = x.transpose(2, 0, 1)[None]                          # height, width, colour -> 1, colour, height, width
    scores, heatmaps = load_model().run(None, {"image": x})
    chances = np.exp(scores[0] - scores[0].max())           # softmax
    chances /= chances.sum()
    heat = np.maximum(heatmaps[0, chances.argmax()], 0)     # keep only the parts that push towards this class
    return chances, heat / max(float(heat.max()), 1e-6)


def show_heat(photo, heat, size=640):
    """Keeps the parts that decided the answer bright and darkens the rest."""
    side = 0.875 * min(photo.size)                          # 224 / 256 of the shorter side
    left, top = (photo.width - side) / 2, (photo.height - side) / 2
    square = photo.resize((size, size), Image.LANCZOS, box=(left, top, left + side, top + side))
    if heat is None:
        return square
    light = Image.fromarray(np.uint8(heat * 255)).resize((size, size), Image.BICUBIC)
    light = np.minimum(np.asarray(light, dtype=np.float32)[..., None] / 255 * 1.15, 1)
    return Image.fromarray(np.uint8(np.asarray(square) * (0.22 + 0.78 * light)))


def get_photo():
    """Returns the chosen photo, or None if there isn't one yet."""
    source = st.segmented_control("Photo", ["Sample photos", "Upload", "Camera"], default="Sample photos")
    if source == "Upload":
        file = st.file_uploader("Choose a photo of one item", type=["jpg", "jpeg", "png", "webp"])
    elif source == "Camera":
        file = st.camera_input("Take a photo of one item")
    else:
        name = st.pills("Pick one", list(SAMPLES), default="Can") or "Can"
        st.session_state["tricky"] = name == "A tricky one"
        file = HERE / SAMPLES[name]
    if source in ("Upload", "Camera"):
        st.session_state["tricky"] = False
    if file is None:
        return None
    try:
        return ImageOps.exif_transpose(Image.open(file)).convert("RGB")   # phone photos can be stored sideways
    except (UnidentifiedImageError, OSError):
        st.error("I couldn't open this file. Try a JPG or PNG photo.")
        return None


st.set_page_config(page_title="Waste classifier", page_icon="♻️", layout="centered")
st.title("Which bin does it go in?")
st.write(
    "Give it a photo of one item. It says if the item is cardboard, glass, metal, paper, plastic or trash, "
    "and shows which part of the photo it looked at."
)

photo = get_photo()
if photo is None:
    st.info("Waiting for a photo. A plain background works best. Your photo is not saved.")
else:
    chances, heat = predict(photo)
    best = int(chances.argmax())
    sure = "over 99% sure" if chances[best] > 0.99 else f"{chances[best]:.0%} sure"
    st.metric("It says", CLASSES[best].capitalize(), sure, delta_color="off", delta_arrow="off")
    left, right = st.columns(2, gap="medium")
    with left:
        on = st.toggle("Show where it looked", value=True)
        st.image(show_heat(photo, heat if on else None), width="stretch")
        if on:
            st.caption("The bright part is what decided the answer.")
    with right:
        table = pd.DataFrame({"Class": [c.capitalize() for c in CLASSES], "Chance": chances * 100})
        st.dataframe(
            table.sort_values("Chance", ascending=False),
            hide_index=True,
            width="stretch",
            column_config={"Chance": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100)},
        )
    if st.session_state.get("tricky"):
        st.warning(
            "This is a glass jar photographed from below, but the model calls it metal. It looks at the round base, "
            "which looks a lot like a can. Glass called metal is its most common mistake."
        )
    elif chances[best] < 0.6:
        st.warning("It isn't sure about this one. Try a closer photo on a plain background.")

st.divider()
st.subheader("How good is it?")
st.markdown(
    """
- It gets **88%** of 384 test photos right. It never saw these photos in training.
- Best at metal and trash: it finds 95% of them. Weakest at glass and plastic, about 80%.
- It learned from photos of single items on a plain background, so a messy photo will confuse it.
"""
)
st.subheader("How it works")
st.markdown(
    f"""
- It is a ResNet-18 that already knew everyday objects (ImageNet). Its last block was trained again on 1,766 waste photos.
- The bright part comes from Grad-CAM: the photo is split into 7 x 7 areas, and each one is scored by how much it pushed towards the answer.
- It runs with ONNX Runtime instead of PyTorch, so the app is small and starts fast.

Photos: [TrashNet](https://github.com/garythung/trashnet) (MIT licence). [See the code and the training notebook]({CODE}).
"""
)
