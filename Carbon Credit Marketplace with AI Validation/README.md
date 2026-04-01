# 🌿 Carbon Credit Marketplace with AI Validation

An industry-ready, AI-powered system designed to audit and validate corporate carbon emission claims. By leveraging multiple Machine Learning regression models, this application predicts expected carbon emissions based on operational data and dynamically flags potentially fraudulent claims using smart AI thresholding.

This project is built to demonstrate a production-ready approach to AI fraud detection for presentation and enterprise evaluation.

---

## ✨ Key Features

*   **Dynamic AI Validation**: Replaces legacy fixed thresholds with a dynamic error limit calculated from the active AI model's Mean Absolute Error (MAE).
*   **Multi-Model Engine**: Trains, evaluates, and compares **Linear Regression**, **Random Forest**, **Gradient Boosting**, and **Support Vector Regressor (SVR)**, automatically saving the best-performing model.
*   **Tier-Based Risk Classification**: Automatically grades claims into qualitative tiers:
    *   🟢 **Strong Valid** (0–5% deviation)
    *   🟡 **Borderline** (5%–Dynamic AI Threshold) - Flagged for review
    *   🔴 **Fraud** (> Dynamic AI Threshold)
*   **Confidence Scoring**: Returns an AI Certainty/Confidence score based on prediction deviation.
*   **Modern Interactive UI**: A clean, responsive frontend that dynamically visualizes the prediction results, tier indicators, and populates a verified marketplace.
*   **FastAPI Backend**: A lightweight, lightning-fast Python API bridging the trained Scikit-Learn models and the web application interface.

---

## 🛠️ Technology Stack

*   **Machine Learning**: `scikit-learn`, `pandas`, `numpy`, `joblib`
*   **Backend Interface**: `FastAPI`, `Uvicorn`
*   **Frontend**: `HTML5`, `Vanilla CSS3`, `Vanilla JavaScript`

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
