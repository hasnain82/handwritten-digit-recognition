
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import os

# 1. Load MNIST dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# 2. Normalize images
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# 3. Build neural network
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(28, 28)),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(128, activation="relu"),

    tf.keras.layers.Dense(64, activation="relu"),

    tf.keras.layers.Dense(10, activation="softmax")
])

# 4. Compile model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# 5. Display model architecture
model.summary()

# 6. Train model
history = model.fit(
    x_train,
    y_train,
    epochs=5,
    batch_size=32,
    validation_split=0.1
)

# 7. Evaluate model
test_loss, test_accuracy = model.evaluate(
    x_test,
    y_test,
    verbose=2
)

print("\nTest Accuracy:", test_accuracy * 100, "%")

# 8. Save trained model
os.makedirs("models", exist_ok=True)

model.save("models/digit_model.keras")

print("\nModel saved successfully!")
