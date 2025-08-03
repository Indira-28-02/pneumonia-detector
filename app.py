import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image

st.title("🩺 Pneumonia Detector from Chest X-rays")

model = load_model("pneumonia_model.h5")

uploaded = st.file_uploader("Upload Chest X-ray", type=["jpg", "png"])

if uploaded is not None:
    # Force convert to RGB to match model input shape (150,150,3)
    img = Image.open(uploaded).convert('RGB').resize((150, 150))
    st.image(img, caption="X-ray Preview", use_column_width=True)

    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)[0][0]
    label = "Pneumonia" if prediction > 0.5 else "Normal"
    
    st.write(f"### Prediction: **{label}** ({prediction:.2f} confidence)")
