# 🧠 Brain Tumor Detection & Classification from MRI Scans

An automated, deep learning-based diagnostic system for multi-class brain tumor classification using MRI scans[cite: 6]. Built with **TensorFlow/Keras** using **EfficientNetB3** and Transfer Learning to assist clinical decision-making with confidence scoring[cite: 6].

---

## 📌 Project Overview
* **Architecture:** Transfer Learning with pre-trained `EfficientNetB3` backbone[cite: 6].
* **Task:** 4-Class Classification (Glioma, Meningioma, Pituitary, No Tumor)[cite: 6].
* **Dataset:** 7,023 MRI images sourced from Kaggle[cite: 6].
* **Test Accuracy:** **96.2%** (with early stopping at epoch 22)[cite: 6].

---

## 🏗️ Model Architecture & Pipeline
1. **Preprocessing:** Resized images to $224 \times 224$ pixels, normalized using EfficientNet built-in preprocessing, and optimized data streaming via `tf.data.AUTOTUNE`[cite: 6].
2. **Backbone:** Frozen `EfficientNetB3` pre-trained on ImageNet[cite: 6].
3. **Classification Head:**
   * GlobalAveragePooling2D[cite: 6]
   * Dense (512 units, ReLU) + Dropout (30%)[cite: 6]
   * Dense (256 units, ReLU) + Dropout (20%)[cite: 6]
   * Dense (4 units, Softmax)[cite: 6]
4. **Training Strategy:** Adam Optimizer ($lr=0.001$), Sparse Categorical Crossentropy, `EarlyStopping` (patience=8), and dynamic learning rate decay (`ReduceLROnPlateau`)[cite: 6].

---

## 📊 Experimental Results

### Per-Class Evaluation Breakdown[cite: 6]
| Tumor Class | Precision | Recall | F1-Score | Avg Confidence |
| :--- | :---: | :---: | :---: | :---: |
| **No Tumor**[cite: 6] | 99%[cite: 6] | 98%[cite: 6] | 0.99[cite: 6] | 98%[cite: 6] |
| **Pituitary**[cite: 6] | 98%[cite: 6] | 97%[cite: 6] | 0.98[cite: 6] | 97%[cite: 6] |
| **Glioma**[cite: 6] | 96%[cite: 6] | 97%[cite: 6] | 0.97[cite: 6] | 94%[cite: 6] |
| **Meningioma**[cite: 6] | 92%[cite: 6] | 94%[cite: 6] | 0.93[cite: 6] | 89%[cite: 6] |

---

## 🔗 Dataset Reference
* [Kaggle Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation)[cite: 6]

## 👥 Authors
* **Mohamed Yasser**[cite: 6]
* Shahd Mohamed[cite: 6]
* Yassin Hany[cite: 6]
* Merna Hesham[cite: 6]
* Mohamed Tamer[cite: 6]
*(Faculty of Information Technology, Misr University for Science and Technology)*[cite: 6]
