
# LungCare | COPD Severity Prediction System

An educational machine learning project that predicts COPD severity categories using lung-function measurements and patient-related features.

## Overview

LungCare is a machine learning-based web application developed using Python and Streamlit. It uses a Decision Tree classifier to classify input records into four COPD severity categories:

- MILD
- MODERATE
- SEVERE
- VERY SEVERE

The application also provides decision-based explanations, optional AI-generated explanations using Google's Gemini API, and prediction history through an SQLite database.

## Project Objective

The objective of LungCare is to demonstrate how machine learning can be used to classify existing COPD severity labels based on available clinical measurements and related features.

**Disclaimer:** This project is an educational prototype and is not clinically validated. It is not intended for medical diagnosis or treatment decisions.


## Key Features

- **COPD Severity Prediction:** Classifies records into four severity categories using a Decision Tree model.
- **Multiple ML Models:** Includes Logistic Regression, Decision Tree, Random Forest, and Support Vector Machine (SVM).
- **Decision-Based Explanation:** Displays the key decision rules behind the predicted class.
- **Gemini AI Integration:** Generates natural-language explanations using Google's Gemini API.
- **Fallback Explanation:** Uses a template-based explanation when the Gemini API is unavailable or its quota is exhausted.
- **Prediction History:** Stores previous predictions and explanations using SQLite.
- **Missing Value Handling:** Uses training-data median values for supported optional fields when they are not provided.
- **Interactive Web Interface:** Built using Streamlit.


## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Model Serialization | Joblib |
| Database | SQLite |
| Generative AI | Google Gemini API |
| Development Environment | VS Code |
| Version Control | Git and GitHub |


## Dataset Information

- **Dataset:** COPD Student Dataset
- **Total Records:** 101
- **Target Variable:** `COPDSEVERITY`
- **Number of Classes:** 4
- **Training Samples:** 80
- **Testing Samples:** 21
- **Train-Test Split:** 80:20
- **Stratification:** Used to preserve class distribution.
- **Random State:** 42

### Target Classes

1. MILD
2. MODERATE
3. SEVERE
4. VERY SEVERE

### Data Preprocessing

- Removed irrelevant columns such as ID and unnamed index columns.
- Removed selected unrelated or diagnosis-related columns.
- Handled missing values using median imputation.
- Fitted the imputer on training data to avoid preprocessing leakage.
- Saved processed training and testing datasets separately.


## Machine Learning Models

The project implements and compares four machine learning algorithms:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Support Vector Machine (SVM)

Class balancing was applied during model training. StandardScaler was used for Logistic Regression and SVM.

### Model Evaluation Results

The following results were obtained on the held-out test dataset of 21 records:

| Model | Test Accuracy |
|---|---:|
| Logistic Regression | 66.67% |
| Decision Tree | 95.24% |
| Random Forest | 80.95% |
| SVM | 76.19% |

### Cross-Validation

A 5-fold stratified cross-validation experiment was also performed on the training dataset.

| Model | Mean CV Accuracy |
|---|---:|
| Logistic Regression | 61.25% |
| Decision Tree | 85.00% |
| Random Forest | 78.75% |
| SVM | 58.75% |

### Selected Model

The Decision Tree classifier was selected for the application based on its evaluation results.

**Important:** The dataset contains only 101 records. These results are preliminary and may not generalize to larger or different datasets. They do not represent clinically validated performance.


## AI-Powered Explanation System

LungCare integrates Google's Gemini API to generate natural-language explanations for machine learning predictions.

### How It Works

1. The Decision Tree model generates a predicted severity class.
2. The application extracts relevant decision-path information.
3. These decision facts are passed to the Gemini API.
4. Gemini generates a human-readable explanation.
5. If the API is unavailable or the quota is exhausted, a template-based fallback explanation is displayed.

### Fallback Mechanism

The application supports template-based explanations to maintain functionality when Gemini API requests fail.

Each explanation includes:
- Predicted severity class.
- Relevant decision conditions.
- Information about automatically defaulted values.
- An educational-use disclaimer.

### API Configuration

The Gemini API key is stored in an environment variable and should never be committed to GitHub.

Example `.env` configuration:

GEMINI_API_KEY=your_api_key_here


## Database & Prediction History

LungCare uses SQLite to store prediction records and their corresponding explanations.

### Stored Information

- Prediction ID
- Timestamp
- Selected ML model
- Predicted severity class
- Input values
- Automatically defaulted fields
- Decision-path information
- Generated explanation
- Explanation source (Gemini or template)
- Prompt version

### Database Features

- Saves prediction history.
- Retrieves recent prediction records.
- Stores explanations for later viewing.
- Uses parameterized SQL queries.
- Stores timestamps in UTC and displays them in Indian Standard Time (IST).

No direct personal identifiers such as names, phone numbers, or contact details are stored.


## Installation & Execution

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd COPD_system
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Gemini API

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_api_key_here
```

### 5. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

**Note:** Ensure that the required processed datasets and trained model files are available in their respective folders before running the application.


## Project Structure

```text
COPD_system/
│
├── app.py
├── app_backup.py
├── preprocessing.py
├── train_model.py
├── train_model_experiment.py
├── train_model_cv.py
├── evaluate_model.py
├── explanation.py
├── database.py
│
├── data/
│   ├── dataset.csv
│   └── processed/
│       ├── X_train.csv
│       ├── X_test.csv
│       ├── y_train.csv
│       └── y_test.csv
│
├── models/
│   ├── decision_tree.joblib
│   ├── logistic_regression.joblib
│   ├── random_forest.joblib
│   └── svm.joblib
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Limitations

- The dataset contains only 101 records, which limits model generalization.
- The test dataset contains only 21 records.
- Gemini API usage is subject to free-tier request quotas and availability.
- The system has not been clinically validated.
- Predictions should not be used for medical diagnosis or treatment decisions.

## Future Scope

- Evaluate models using larger and more diverse datasets.
- Improve model generalization through further experimentation.
- Explore additional machine learning algorithms.
- Improve the AI explanation system.
- Enhance data validation and application usability.


## Dataset Source

The project uses the COPD Student Dataset.

- **Source:** [Kaggle – COPD Student Dataset](https://www.kaggle.com/datasets/prakharrathi25/copd-student-dataset/data)
- **Dataset Author:** Prakhar Rathi

Please refer to the original dataset page for its usage terms and licensing information.

## Team Contributions

This project was developed collaboratively by a team of four members.

| Area | Responsibility |
|---|---|
| Streamlit UI | Application interface and user interaction |
| Data Preprocessing | Data cleaning and preprocessing |
| Machine Learning | Model training and evaluation |
| LLM & Database | AI-generated explanations and prediction history |