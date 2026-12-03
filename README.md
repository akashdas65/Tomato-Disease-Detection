# 🍅 TomatoAI – Tomato Leaf Disease Detection

**An AI-Powered Tomato Leaf Disease Classification System using Deep Learning and Machine Learning**

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-red?logo=streamlit)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-yellow?logo=scikitlearn)
![Status](https://img.shields.io/badge/Project-Completed-success)

TomatoAI is an intelligent image classification application that detects tomato leaf diseases using five trained Machine Learning and Deep Learning models.

Users can upload a tomato leaf image, select a trained AI model, and receive a predicted disease classification through an interactive Streamlit dashboard.

---

## 📌 Table of Contents

- [Project Overview](#-project-overview)
- [Key Features](#-key-features)
- [Dataset Information](#-dataset-information)
- [Supported Disease Classes](#-supported-disease-classes)
- [Machine Learning Models](#-machine-learning-models)
- [Model Performance](#-model-performance)
- [Technology Stack](#-technology-stack)
- [Project Architecture](#-project-architecture)
- [Project Structure](#-project-structure)
- [Installation and Setup](#-installation-and-setup)
- [Running the Application](#-running-the-application)
- [How to Use](#-how-to-use)
- [Prediction Workflow](#-prediction-workflow)
- [Important Notes](#-important-notes)
- [Future Improvements](#-future-improvements)
- [Author](#-author)
- [Acknowledgements](#-acknowledgements)

---

## 🎯 Project Overview

TomatoAI aims to simplify tomato leaf disease identification using artificial intelligence.

Plant diseases can negatively affect agricultural productivity. Early identification of visible leaf diseases can help farmers and agricultural researchers investigate potential problems sooner.

This project uses image classification techniques to recognize ten tomato leaf categories.

The application implements both deep learning and traditional machine learning approaches and provides a common interface for comparing their predictions.

### Main Objectives

- Develop an automated tomato leaf disease classification system.
- Implement and compare multiple ML and DL algorithms.
- Apply transfer learning using MobileNetV2.
- Evaluate models using accuracy and macro F1-score.
- Build an interactive web application using Streamlit.
- Make trained models accessible through an image-upload interface.

---

## ✨ Key Features

### 🖼️ Image Upload
- Upload tomato leaf images in JPG, JPEG, and PNG formats.
- Preview uploaded images before prediction.
- Automatically resize images to 256 × 256 pixels.

### 🧠 Multiple AI Models
Five trained models are integrated:

- Custom Convolutional Neural Network
- MobileNetV2
- Support Vector Machine
- K-Nearest Neighbors
- Random Forest

### 📊 Model Performance Dashboard
- Compare model test accuracy.
- Compare macro F1-scores.
- View model evaluation results.

### 🍃 Disease Classification
- Predict one of ten tomato leaf categories.
- Display the predicted disease.
- Show the relevant model score.

### 🎨 Interactive User Interface
- Modern dark-green dashboard.
- Sidebar navigation.
- Separate prediction and performance pages.
- Responsive layout for different screen sizes.

---

## 📊 Dataset Information

**Dataset Name:** Tomato Leaf Disease Dataset (PlantVillage)

**Dataset Source:** Kaggle

**Original Dataset Author/Publisher:** Kaustubh B999

**Dataset Link:**  
https://www.kaggle.com/datasets/kaustubhb999/tomatoleaf

### Dataset Details

| Attribute | Details |
|---|---|
| Dataset Name | Tomato Leaf Disease Dataset |
| Source | PlantVillage |
| Image Size | 256 × 256 pixels |
| Image Format | RGB |
| Number of Classes | 10 |
| Processed Images | 5,000 |

### Processed Dataset Distribution

| Dataset Split | Images |
|---|---:|
| Training | 4,000 |
| Validation | 500 |
| Testing | 500 |
| **Total** | **5,000** |

The processed dataset was organized into training, validation, and testing directories for model development and evaluation.

**Note:** The test images were sampled from the available dataset sources and were also used during model comparison. Therefore, these results should not be interpreted as evaluation on a completely untouched independent holdout dataset.

---

## 🌿 Supported Disease Classes

TomatoAI supports the following ten categories:

| No. | Disease Class |
|---:|---|
| 1 | Tomato Bacterial Spot |
| 2 | Tomato Early Blight |
| 3 | Tomato Late Blight |
| 4 | Tomato Leaf Mold |
| 5 | Tomato Septoria Leaf Spot |
| 6 | Tomato Spider Mites |
| 7 | Tomato Target Spot |
| 8 | Tomato Yellow Leaf Curl Virus |
| 9 | Tomato Mosaic Virus |
| 10 | Tomato Healthy |

---

## 🧠 Machine Learning Models

The project implements five different classification approaches.

### 1. Custom CNN

A custom Convolutional Neural Network developed for tomato leaf image classification.

Architecture includes:
- Convolutional layers
- Batch Normalization
- Max Pooling
- Global Average Pooling
- Dense layers
- Dropout
- Softmax output layer

### 2. MobileNetV2

A transfer learning approach using the pretrained MobileNetV2 architecture.

Implementation includes:
- ImageNet pretrained weights
- Frozen feature extraction layers
- Custom classification head
- Fine-tuning of selected layers
- Batch Normalization layers kept frozen during fine-tuning

### 3. Support Vector Machine (SVM)

An SVM classifier trained using MobileNetV2 image features with an RBF kernel.

### 4. K-Nearest Neighbors (KNN)

A KNN classifier trained using extracted MobileNetV2 features.

### 5. Random Forest

An ensemble-based Random Forest classifier trained using extracted image features.

---

## 📈 Model Performance

The following results were obtained during model evaluation.

| Model | Test Accuracy | Macro F1-Score |
|---|---:|---:|
| Custom CNN | **96.20%** | **96.21%** |
| MobileNetV2 | 92.40% | 92.41% |
| SVM | 83.80% | 83.70% |
| KNN | 73.00% | 71.98% |
| Random Forest | 71.60% | 71.06% |

### Performance Highlights

- Custom CNN achieved the highest test accuracy of **96.20%**.
- MobileNetV2 achieved **92.40%** test accuracy.
- SVM performed better than KNN and Random Forest.
- Traditional machine learning models used MobileNetV2 feature extraction.

**Evaluation note:** The reported test set was reused during model comparison. These figures are project evaluation results, not a final independent generalization estimate.

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras |
| Machine Learning | Scikit-learn |
| Numerical Processing | NumPy |
| Image Processing | Pillow |
| Web Application | Streamlit |
| Model Serialization | Joblib |
| Development Environment | Google Colab, VS Code |
| Version Control | Git, GitHub |

---

## 🏗️ Project Architecture

```text
                 USER
                   |
                   v
          Upload Tomato Leaf Image
                   |
                   v
             Streamlit UI
                   |
                   v
          Image Preprocessing
             256 x 256 RGB
                   |
                   v
          Select Classification Model
                   |
          +--------+---------+
          |        |         |
          v        v         v
        Custom  MobileNet  Traditional
         CNN      V2          ML
                             |
                    MobileNetV2 Feature
                         Extraction
                             |
                    +--------+--------+
                    |        |        |
                    v        v        v
                   KNN      SVM       RF
                    |        |        |
                    +--------+--------+
                             |
                             v
                    Predicted Disease
                             |
                             v
                     Display Results
```

---

## 📁 Project Structure

```text
Tomato-Disease-Detection/
│
├── app/
│   └── app.py
│
├── models/
│   ├── custom_cnn.keras
│   ├── mobilenetv2.keras
│   ├── knn.pkl
│   ├── svm.pkl
│   └── random_forest.pkl
│
├── dataset/
│   └── processed/
│       ├── train/
│       ├── val/
│       └── test/
│
├── tomato_disease_models.zip
│
├── README.md
│
└── .gitignore
```

**Important:** The dataset and trained model files are not necessarily included in the Git repository. Keep large files out of Git unless you intentionally configure Git LFS or another storage solution.

---

## ⚙️ Installation and Setup

### Prerequisites

Install the following:

- Python 3.10 or later
- pip
- Git
- Visual Studio Code (recommended)

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Navigate into the project directory:

```bash
cd Tomato-Disease-Detection
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install streamlit tensorflow scikit-learn numpy pillow joblib
```

### Step 4: Add Trained Models

Place all five trained model files inside the `models/` directory:

```text
models/
├── custom_cnn.keras
├── mobilenetv2.keras
├── knn.pkl
├── svm.pkl
└── random_forest.pkl
```

Make sure the filenames match exactly.

---

## ▶️ Running the Application

From the project root directory, execute:

```bash
streamlit run app/app.py
```

Streamlit will provide a local URL, usually:

```text
http://localhost:8501
```

Open this URL in your browser.

**Note:** The application also loads an ImageNet MobileNetV2 feature extractor for KNN, SVM, and Random Forest predictions. Its pretrained weights may need to download the first time the application runs.

---

## 📖 How to Use

1. Start the Streamlit application.
2. Open the TomatoAI dashboard.
3. Navigate to Disease Detection.
4. Upload a tomato leaf image.
5. Select one of the five trained models.
6. Click the Analyze Leaf button.
7. View the predicted disease and model score.
8. Visit Model Performance to compare the evaluation metrics.

---

## 🔄 Prediction Workflow

1. **Image Upload:** The user uploads a tomato leaf image.
2. **Image Processing:** The image is converted to RGB and resized to 256 × 256.
3. **Model Selection:** The user selects a classification model.
4. **Feature Extraction:** Traditional ML models use MobileNetV2 features.
5. **Classification:** The selected model predicts the class.
6. **Result Display:** The application displays the predicted category and relevant score.

---

## ⚠️ Important Notes

- The system predicts image categories; it does not provide a confirmed agricultural diagnosis.
- Prediction quality depends on image quality and similarity to the training data.
- SVM uses a decision score because its saved classifier was trained without probability estimation enabled. This score is **not a probability or confidence percentage**.
- CNN and MobileNetV2 output scores are model softmax scores, not necessarily calibrated probabilities.
- KNN and Random Forest display their predicted-class probability estimates.
- The reported test results have the evaluation limitation described in the dataset section.

---

## 🔮 Future Improvements

Potential future enhancements include:

- Add more plant disease categories.
- Integrate explainable AI using Grad-CAM.
- Add disease-specific prevention and treatment information.
- Improve model calibration.
- Add prediction history and downloadable reports.
- Deploy the application to a cloud platform.
- Add user authentication and database integration.
- Evaluate on a completely independent external dataset.
- Add automated tests and CI/CD workflows.

---

## 👨‍💻 Author

**Akash Das**

Project: TomatoAI – Tomato Leaf Disease Detection

Developed using Python, TensorFlow, Scikit-learn, and Streamlit.

---

## 🙏 Acknowledgements

- **PlantVillage:** For the tomato leaf image dataset.
- **Kaggle:** For dataset hosting and accessibility.
- **TensorFlow and Keras:** For deep learning tools.
- **Scikit-learn:** For machine learning algorithms.
- **Streamlit:** For the interactive web application framework.

---

## 📄 License

This project is developed for educational and research purposes.

Please refer to the original dataset source for its licensing and usage conditions.

---

⭐ If you find this project interesting, consider giving the repository a star!
