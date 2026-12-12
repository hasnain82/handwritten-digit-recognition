# Handwritten Digit Recognition using Deep Learning

A Deep Learning project that recognizes handwritten digits (0–9) using a Neural Network built with TensorFlow and Keras.

## Project Overview

This project uses the MNIST handwritten digit dataset to train a neural network that recognizes handwritten numerical digits from images.

The trained model is integrated into a Streamlit web application where users can upload handwritten digit images and receive predictions.

## Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Matplotlib
- Scikit-learn
- Streamlit
- Pillow

## Dataset

The project uses the MNIST dataset.

- Training images: 60,000
- Testing images: 10,000
- Image dimensions: 28 × 28 pixels
- Classes: 0–9

## Model Architecture

The neural network contains:

1. Input layer: 28 × 28 pixels
2. Flatten layer
3. Dense layer: 128 neurons (ReLU)
4. Dense layer: 64 neurons (ReLU)
5. Output layer: 10 neurons (Softmax)

## Model Performance

**Test Accuracy: 96.98%**

The model was trained for 5 epochs using the Adam optimizer.

## Features

- Handwritten digit recognition (0–9).
- Image upload through Streamlit.
- Image preprocessing and normalization.
- Digit prediction.
- Prediction confidence.
- Prediction probability visualization.
- Confusion matrix and classification report.

## Project Structure

```text
handwritten-digit-recognition/
│
├── models/
│   └── digit_model.keras
│
├── train.py
├── predict.py
├── evaluate.py
├── preprocessing.py
├── load_dataset.py
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/hasnain82/handwritten-digit-recognition.git
```

### 2. Navigate to the project directory

```bash
cd handwritten-digit-recognition
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment (Windows)

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit application

```bash
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser.

## Train the Model

To train the neural network again:

```bash
python train.py
```

## Model Evaluation

To evaluate the model and generate the confusion matrix:

```bash
python evaluate.py
```

## Application Screenshot

Add your Streamlit application screenshot here.

![Handwritten Digit Recognition Application](screenshots/app1.png)


![Handwritten Digit Recognition Application](screenshots/app2.png)


![Handwritten Digit Recognition Application](screenshots/app3.png)

## Learning Outcomes

Through this project, I learned:

- Fundamentals of Artificial Neural Networks.
- Data preprocessing and normalization.
- Training and testing machine learning models.
- ReLU and Softmax activation functions.
- Model evaluation using accuracy, precision, recall and F1-score.
- Confusion matrix visualization.
- Deploying a trained model through Streamlit.

## Author

Hasnain

## License

This project is available for educational and learning purposes.