# 🧠 Brain Tumor Detection & Classification from MRI Scans

An automated deep learning system for **multi-class brain tumor classification** using MRI scans. The project uses **TensorFlow/Keras, EfficientNetB3, and Transfer Learning** to classify MRI images into four categories and provide prediction confidence scores.

> **Note:** This project is intended for educational and research purposes and is not a substitute for professional medical diagnosis.

---

## 📌 Project Overview

* **Architecture:** Transfer Learning with EfficientNetB3
* **Task:** 4-Class MRI Classification
* **Classes:** Glioma, Meningioma, Pituitary, No Tumor
* **Dataset:** 7,023 MRI images
* **Test Accuracy:** **96.2%**
* **Framework:** TensorFlow / Keras
* **Training:** Early stopping at epoch 22

---

## 🏗️ Model Architecture & Pipeline

### 1. Image Preprocessing

* Images are resized to **224 × 224 pixels**.
* EfficientNet preprocessing is used for image normalization.
* `tf.data.AUTOTUNE` is used to improve data loading and performance.

### 2. Feature Extraction

The model uses **EfficientNetB3**, pre-trained on the **ImageNet** dataset, as the main feature extraction backbone.

Initially, the EfficientNetB3 layers are frozen during training.

### 3. Classification Head

The classification head consists of:

* `GlobalAveragePooling2D`
* `Dense(512, activation="relu")`
* `Dropout(0.30)`
* `Dense(256, activation="relu")`
* `Dropout(0.20)`
* `Dense(4, activation="softmax")`

### 4. Training Strategy

* **Optimizer:** Adam
* **Learning Rate:** 0.001
* **Loss Function:** Sparse Categorical Crossentropy
* **Early Stopping:** Patience = 8
* **Learning Rate Scheduler:** ReduceLROnPlateau

---

## 📊 Experimental Results

### Per-Class Evaluation

| Tumor Class    | Precision | Recall | F1-Score | Avg. Confidence |
| :------------- | :-------: | :----: | :------: | :-------------: |
| **No Tumor**   |    99%    |   98%  |   0.99   |       98%       |
| **Pituitary**  |    98%    |   97%  |   0.98   |       97%       |
| **Glioma**     |    96%    |   97%  |   0.97   |       94%       |
| **Meningioma** |    92%    |   94%  |   0.93   |       89%       |

### Overall Performance

**Test Accuracy: 96.2%**

The results show strong classification performance across all four classes, with the highest performance achieved for the **No Tumor** and **Pituitary** classes.

---

## 🚀 How to Run

### 1. Clone the Repository

```bash
git clone <repository-url>
cd <repository-folder>
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Train the Model

```bash
python train.py
```

### 4. Run Inference

```bash
python inference.py
```

---

## 📁 Project Structure

```text
Brain-Tumor-Detection/
│
├── train.py
├── inference.py
├── requirements.txt
├── README.md
│
├── dataset/
│   ├── glioma/
│   ├── meningioma/
│   ├── pituitary/
│   └── no_tumor/
│
└── models/
    └── trained_model/
```

---

## 🧠 Classification Classes

The model classifies MRI scans into four categories:

1. **Glioma**
2. **Meningioma**
3. **Pituitary Tumor**
4. **No Tumor**

---

## 📦 Dataset

The project uses a brain tumor MRI dataset containing **7,023 MRI images** sourced from Kaggle.

**Dataset:** Brain Tumor MRI Dataset

---

## 👥 Authors

* **Mohamed Yasser**
* **Shahd Mohamed**
* **Yassin Hany**
* **Merna Hesham**
* **Mohamed Tamer**

**Faculty of Information Technology**
**Misr University for Science and Technology (MUST)**

---

## ⚠️ Disclaimer

This project is developed for **educational and research purposes**. The model's predictions should not be considered a medical diagnosis. Any real medical decision should be made by a qualified healthcare professional.
