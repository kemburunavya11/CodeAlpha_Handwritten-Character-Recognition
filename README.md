# Task 3: Handwritten Character & Word Recognition System

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.25%2B-ff4b4b.svg)](https://streamlit.io/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.6%2B-green.svg)](https://opencv.org/)

An end-to-end deep learning and computer vision system to recognize handwritten digits, characters, and full words. The project implements two distinct approaches:
1. **Segmentation-based OCR Pipeline**: Segment word images into individual characters using OpenCV contours, then classify each character with a Convolutional Neural Network (CNN).
2. **End-to-End Sequence Modeling**: Model words directly from pixel inputs using a Convolutional Recurrent Neural Network (CRNN) trained with Connectionist Temporal Classification (CTC) Loss.

---

## 🌟 Key Features

* **Single Character Recognition**: Interactive drawing canvas in Streamlit with real-time CNN prediction and confidence charts.
* **Handwritten Word Segmentation**: Upload word images, see binarization (Otsu's thresholding) and contour bounding boxes, and reconstruct the word character-by-character.
* **CRNN End-to-End Recognition**: Generates synthetic words and feeds them into a CRNN (CNN feature extractor + Bi-LSTM) to perform text recognition without manual segmentation.
* **CPU-friendly Fast Training**: Supports training subsets for lightning-fast training on CPU-only machines.

---

## 📂 Project Structure

```text
task-03/
├── data/                  # Raw MNIST/EMNIST dataset archives
├── models/                # Trained PyTorch model checkpoint weights
│   ├── cnn_model_mnist.pth
│   └── crnn_model_mnist.pth
├── app.py                 # Streamlit graphical user interface
├── dataset.py             # PyTorch character and synthetic word datasets
├── demo.py                # Command-line testing script
├── models.py              # DigitCharCNN and CRNN network definitions
├── requirements.txt       # Python package dependencies
├── segmentation.py        # OpenCV character segmentation pipeline
└── train.py               # Model training script for both CNN & CRNN
```

---

## 🛠️ Installation & Setup

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Verify datasets**: Ensure MNIST dataset files are in `data/MNIST/raw/`.

---

## 🚀 Usage Guide

### 1. Training the Models
The training script supports CLI flags to configure datasets, model types, epochs, and subsets:

* **Train CNN Classifier (MNIST)**:
  ```bash
  python train.py --model cnn --epochs 2 --subset 10000
  ```
  *(Achieves ~97% validation accuracy in under 1 minute)*

* **Train CRNN Sequence Model (MNIST Words)**:
  ```bash
  python train.py --model crnn --epochs 5 --subset 2000
  ```

### 2. Testing via CLI Demo
Run the console-based inference demo to load checkpoints and predict samples:
```bash
python demo.py
```

### 3. Launching the Interactive Web App
Launch the interactive Streamlit dashboard:
```bash
streamlit run app.py
```
Open **[http://localhost:8501](http://localhost:8501)** in your browser to view the application.

---

## 🧠 Algorithms & Methodologies

### 1. Convolutional Neural Network (CNN)
The `DigitCharCNN` model classifies individual `28x28` character inputs. It consists of:
* Two convolutional layers with Batch Normalization and ReLU activations.
* Max Pooling for spatial dimension reduction.
* Dropout layers to prevent overfitting.
* Dense classification projection.

### 2. Character Segmentation (OpenCV)
The segmentation pipeline in `segmentation.py` processes word images:
1. Grayscale conversion.
2. Otsu's binarization (`cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU`) to yield white characters on a black background.
3. Contour extraction (`cv2.findContours`) and filtering out small noise.
4. Left-to-right sorting based on spatial coordinates.
5. Squaring (padding) and resizing character crops to `28x28` for neural net input.

### 3. CRNN + CTC Loss
The `CRNN` model performs sequence recognition without manual character segmentation:
* **CNN Backbone**: Extracts convolutional feature representation maps from a `160x32` image, reducing the size to `256 x 1 x 40` (40 columns of feature maps).
* **Map-to-Sequence**: Converts spatial features into a 40-step sequence.
* **RNN Sequence Modeler**: Uses a 2-layer Bidirectional LSTM (`hidden_size=128`) to capture contextual sequence modeling.
* **Transcription**: Projects outputs to character space plus a CTC Blank token (index 0) and computes probability paths using PyTorch's `nn.CTCLoss` and greedy decoding.
