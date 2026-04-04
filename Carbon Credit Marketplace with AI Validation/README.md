# 🌿 Carbon Credit Marketplace with AI Validation

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-green)
![Machine Learning](https://img.shields.io/badge/ML-Scikit--Learn-orange)
![Status](https://img.shields.io/badge/Status-Production--Ready-brightgreen)

An industry-ready, AI-powered system designed to **audit and validate corporate carbon emission claims**.  
This application leverages Machine Learning models to **predict expected emissions** and intelligently **detect fraudulent claims using dynamic AI validation**.

🚀 Built for **enterprise-level evaluation, MCA final year project presentation, and real-world AI fraud detection use cases**.

---

## 📌 Table of Contents

- [✨ Key Features](#-key-features)
- [🛠️ Technology Stack](#️-technology-stack)
- [🏗️ System Architecture](#️-system-architecture)
- [🚀 Getting Started](#-getting-started)
- [📊 Model Details](#-model-details)
- [📂 Project Structure](#-project-structure)
- [🔮 Future Improvements](#-future-improvements)
- [👨‍💻 Author](#-author)
- [📜 License](#-license)

---

## ✨ Key Features

### 🤖 AI-Powered Validation
- Dynamic validation using **Mean Absolute Error (MAE)**
- Eliminates outdated fixed-threshold systems

### 📊 Multi-Model Engine
- Linear Regression  
- Random Forest  
- Gradient Boosting  
- Support Vector Regressor (SVR)  
✔ Automatically selects the **best-performing model**

### 🚨 Smart Risk Classification
- 🟢 **Strong Valid** → 0–5% deviation  
- 🟡 **Borderline** → 5% to AI Threshold  
- 🔴 **Fraud** → Above AI Threshold  

### 🎯 Confidence Score
- AI-generated **certainty score** based on prediction deviation

### 💻 Modern UI
- Interactive dashboard  
- Real-time validation results  
- Visual risk indicators  

### ⚡ FastAPI Backend
- High-performance API  
- Seamless ML integration  

---

## 🛠️ Technology Stack

### 🔹 Machine Learning
- `scikit-learn`
- `pandas`
- `numpy`
- `joblib`

### 🔹 Backend
- `FastAPI`
- `Uvicorn`

### 🔹 Frontend
- `HTML5`
- `CSS3`
- `JavaScript`

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    A[User Input Data] --> B[Frontend UI]
    B --> C[FastAPI Backend]
    C --> D[ML Model Prediction]
    D --> E[Validation Logic]
    E --> F[Risk Classification]
    F --> G[Dashboard Output]
```

---

## 🚀 Getting Started

### 1. Prerequisites

Ensure you have Python 3.9+ installed. It is recommended to use a virtual environment.

```bash
# Clone the repository and navigate into the project directory
cd "Carbon Credit Marketplace with AI Validation"

# Install required dependencies
pip install fastapi uvicorn pandas numpy scikit-learn matplotlib joblib
```

### 2. Train the AI Models (Optional if already trained)

To generate the active AI pipeline and evaluation metrics, run the training engine:

```bash
python train_models.py
```
This script will:
1. Load dataset (`carbon_emission_dataset_with_Industry.csv`).
2. Train all 4 regression models.
3. Automatically export `best_model.pkl` and a `metrics.json` (required for dynamic thresholding).
4. Save a comparison chart `model_comparison.png` for review.

### 3. Start the Inference Server

Launch the FastAPI backend serving the validation logic:

```bash
uvicorn app:app --reload
```
*The server will typically start at `http://127.0.0.1:8000`.*

### 4. Run the Client Application

Simply open the `index.html` file in any modern web browser. 
Alternatively, use a local server for the best experience:
```bash
npx serve . 
# Or using python's built-in server
python -m http.server 3000
```
Navigate to your local browser *(e.g. `http://localhost:3000`)* and start auditing claims!

---

## 📊 System Architecture

1.  **Input Component**: The frontend captures deep operational data (energy use, transport miles, process efficiency, etc).
2.  **API Component**: Converts data formats and handles feature engineering precisely aligned with the training pipeline.
3.  **Inference Component**: The loaded AI model returns a precise `tCO2e` prediction.
4.  **Validation Logic**: The actual claim is compared against the prediction. The allowed margin of error is calculated using the model's MAE dynamically scaled.
5.  **Output Component**: The user interface is dynamically updated with the Confidence Score, Risk Classification, and Color Indication. Validated footprints are sent to the Marketplace.

---

## 👨‍💻 Prepared For
*Advanced AI Fraud Detection and Mentorship Presentation*
