
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps, ImageFilter
import os

# Page configuration
st.set_page_config(
    page_title="AI Digit Recognition",
    page_icon="🔢",
    layout="centered"
)

# Load trained model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "models/digit_model.keras"
    )

model = load_model()

# Application heading
st.title("🔢 Handwritten Digit Recognition")

st.write(
    "Upload a handwritten digit image and let "
    "our AI model recognize it."
)

st.info(
    "For best results, upload a clear image of one "
    "black handwritten digit on a white background."
)

# Image upload
uploaded_file = st.file_uploader(
    "Upload your digit image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    # Read uploaded image
    image = Image.open(uploaded_file).convert("L")

    st.subheader("Uploaded Image")
    st.image(
        image,
        caption="Your uploaded digit",
        width=250
    )

    if st.button("Predict Digit", type="primary"):

        # Invert image:
        # White background becomes black
        # Black digit becomes white
        image = ImageOps.invert(image)

        # Improve contrast
        image = ImageOps.autocontrast(image)

        # Remove minor noise
        image = image.filter(ImageFilter.MedianFilter(size=3))

        # Detect digit boundaries
        image = image.point(
            lambda pixel: 255 if pixel > 50 else 0
        )

        bbox = image.getbbox()

        if bbox is None:
            st.error("No digit detected. Please upload another image.")

        else:
            # Crop around digit
            image = image.crop(bbox)

            # Resize while maintaining aspect ratio
            image.thumbnail((20, 20))

            # Create 28x28 black canvas
            canvas = Image.new("L", (28, 28), 0)

            # Center the digit
            x = (28 - image.width) // 2
            y = (28 - image.height) // 2

            canvas.paste(image, (x, y))

            # Convert image into NumPy array
            processed_image = np.array(
                canvas,
                dtype="float32"
            ) / 255.0

            # Prepare input for neural network
            input_image = processed_image.reshape(
                1, 28, 28
            )

            # Make prediction
            predictions = model.predict(
                input_image,
                verbose=0
            )

            predicted_digit = int(
                np.argmax(predictions[0])
            )

            confidence = float(
                np.max(predictions[0]) * 100
            )

            # Display processed image
            st.subheader("Processed Image")

            st.image(
                canvas,
                caption="Image given to the neural network",
                width=200
            )

            # Display prediction
            st.success("Prediction completed!")

            st.metric(
                "Predicted Digit",
                predicted_digit
            )

            st.metric(
                "Confidence",
                f"{confidence:.2f}%"
            )

            # Display probabilities
            st.subheader("Prediction Probabilities")

            for digit, probability in enumerate(predictions[0]):
                st.write(
                    f"Digit {digit}: {probability * 100:.2f}%"
                )

                st.progress(float(probability))

st.divider()

st.caption(
    "Built using Python, TensorFlow, Keras, NumPy and Streamlit."
)
