
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

# Load trained model
model = tf.keras.models.load_model("models/digit_model.keras")

# Load testing dataset
(_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Normalize images
x_test = x_test.astype("float32") / 255.0

# Get predictions for all test images
predictions = model.predict(x_test, verbose=1)

# Convert probabilities into predicted digits
y_pred = np.argmax(predictions, axis=1)

# Calculate confusion matrix
cm = confusion_matrix(y_test, y_pred)

# Display confusion matrix
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=range(10)
)

display.plot(cmap="Blues", values_format="d")
plt.title("MNIST Confusion Matrix")
plt.show()

# Print classification report
print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        y_pred,
        digits=4
    )
)
