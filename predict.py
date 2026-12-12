
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# Load trained model
model = tf.keras.models.load_model("models/digit_model.keras")

# Load MNIST testing dataset
(_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Normalize images
x_test = x_test.astype("float32") / 255.0

# Select one image
index = 0

image = x_test[index]
actual_digit = y_test[index]

# Predict digit
prediction = model.predict(
    np.expand_dims(image, axis=0),
    verbose=0
)

predicted_digit = np.argmax(prediction[0])
confidence = np.max(prediction[0]) * 100

# Display results
print("Actual digit:", actual_digit)
print("Predicted digit:", predicted_digit)
print("Confidence:", round(confidence, 2), "%")

# Display image
plt.imshow(image, cmap="gray")
plt.title(
    f"Actual: {actual_digit} | Predicted: {predicted_digit}"
)
plt.axis("off")
plt.show()
