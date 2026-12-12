
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# Load MNIST dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Check original pixel values
print("Before normalization:")
print("Minimum:", x_train.min())
print("Maximum:", x_train.max())

# Normalize images
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Check normalized pixel values
print("\nAfter normalization:")
print("Minimum:", x_train.min())
print("Maximum:", x_train.max())

# Display original and normalized images
plt.figure(figsize=(8, 4))

plt.subplot(1, 2, 1)
plt.imshow(
    tf.keras.datasets.mnist.load_data()[0][0][0],
    cmap="gray"
)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(x_train[0], cmap="gray")
plt.title("Normalized Image")
plt.axis("off")

plt.show()
