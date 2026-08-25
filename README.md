# 🧠 Brain Tumor Detection & Classification from MRI Scans

An automated, deep learning-based diagnostic system for multi-class brain tumor classification using MRI scans. Built with **TensorFlow/Keras** using **EfficientNetB3** and Transfer Learning to assist clinical decision-making with confidence scoring.

---

## 📌 Project Overview
* **Architecture:** Transfer Learning with pre-trained `EfficientNetB3` backbone
* **Task:** 4-Class Classification (Glioma, Meningioma, Pituitary, No Tumor)
* **Dataset:** 7,023 MRI images sourced from Kaggle
* **Test Accuracy:** **96.2%** (with early stopping at epoch 22)

---

## 🏗️ Model Architecture & Pipeline
1. **Preprocessing:** Resized images to 224x224 pixels, normalized using EfficientNet built-in preprocessing, and optimized data streaming via `tf.data.AUTOTUNE`.
2. **Backbone:** Frozen `EfficientNetB3` pre-trained on ImageNet.
3. **Classification Head:**
   * GlobalAveragePooling2D
   * Dense (512 units, ReLU) + Dropout (30%)
   * Dense (256 units, ReLU) + Dropout (20%)
   * Dense (4 units, Softmax)
4. **Training Strategy:** Adam Optimizer (lr=0.001), Sparse Categorical Crossentropy, `EarlyStopping` (patience=8), and dynamic learning rate decay (`ReduceLROnPlateau`).

---

## 📊 Experimental Results

### Per-Class Evaluation Breakdown
| Tumor Class | Precision | Recall | F1-Score | Avg Confidence |
| :--- | :---: | :---: | :---: | :---: |
| **No Tumor** | 99% | 98% | 0.99 | 98% |
| **Pituitary** | 98% | 97% | 0.98 | 97% |
| **Glioma** | 96% | 97% | 0.97 | 94% |
| **Meningioma** | 92% | 94% | 0.93 | 89% |

---

## 🚀 How to Run

### 1. Training
```bash
python train.py
