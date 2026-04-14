# 🧠 AI-Powered Medical Image Analysis System

## 📌 Overview
This project is a deep learning-based system that analyzes chest X-ray images to detect pneumonia using AI.

It simulates a real-world healthcare AI system used in hospitals and diagnostic centers.

---

## 🎯 Problem Statement
Manual diagnosis of X-ray images is time-consuming and prone to human error.  
This system assists doctors by providing automated disease detection.

---

## 🏥 Industry Relevance
AI-powered medical imaging is transforming healthcare by:
- Improving diagnostic accuracy
- Reducing human error
- Enabling faster analysis
- Supporting clinical decision-making

---

## 🧠 Features
- Image preprocessing pipeline
- Transfer learning (MobileNetV2)
- Model training & validation
- Accuracy & loss visualization
- Confusion matrix evaluation
- Prediction on new X-ray images

---

## 🛠️ Tech Stack
- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- Matplotlib
- Scikit-learn

---

## ⚙️ Workflow

Input Image → Preprocessing → CNN Model → Prediction → Output

---

## 📊 Results
- Accuracy: ~58% (CPU training)
- Confusion matrix generated
- Classification report included

---

## 📸 Outputs

![Accuracy](images/accuracy.png)
![Loss](images/loss.png)
![Confusion Matrix](images/confusion_matrix.png)
!![Sample image](sample_image.png)
 ![ Test image](test_image.png)

---

## 🧪 Prediction

Input: Chest X-ray image  
Output: NORMAL / PNEUMONIA  

---

## 🚀 How to Run

```bash
git clone https://github.com/tanusoul/AI-Medical-Image-Analysis.git
cd AI-Medical-Image-Analysis

python -m venv venv
venv\Scripts\activate

pip install -r requirements.txt

python main.py