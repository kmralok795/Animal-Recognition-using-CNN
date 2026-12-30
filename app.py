import json
import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf

st.set_page_config(page_title="90-Class Animal Classifier", page_icon="🐾", layout="centered")

@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model("best_animal_model.keras")
    with open("class_names.json", "r") as f:
        class_names = json.load(f)
    return model, class_names

model, class_names = load_artifacts()

st.title("🐾 Multi-Class Animal Recognition")
st.write("Upload an animal photo and the fine-tuned **MobileNetV2** model will predict the top 3 matches across **90 animal classes**.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    with st.spinner("Analyzing image..."):
        img_resized = image.resize((224, 224))
        img_array = np.expand_dims(np.array(img_resized, dtype=np.float32), axis=0)
        probs = model.predict(img_array, verbose=0)[0]
        top_indices = np.argsort(probs)[::-1][:3]

    st.subheader("Top 3 Predictions")
    for rank, idx in enumerate(top_indices, start=1):
        label = class_names[idx].replace("_", " ").title()
        confidence = float(probs[idx])
        st.write(f"**{rank}. {label}** — {confidence * 100:.2f}%")
        st.progress(confidence)