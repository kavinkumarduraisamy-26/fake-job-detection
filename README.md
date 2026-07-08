# AI-Based Fake Job Posting Detection System Using Machine Learning

This project is a college mini project that detects whether a job posting is genuine or fake using NLP and supervised machine learning. It includes a modular Python codebase, a multi-page Streamlit application, a training pipeline with model comparison and hyperparameter tuning, and a viva-friendly notebook.

## Project Overview

- Objective: classify job postings into `Genuine Job` or `Fake Job`
- Core technique: text preprocessing + TF-IDF vectorization + supervised ML
- Deployment layer: Streamlit dashboard with prediction, analytics, and model performance pages
- Deliverable type: mini project, final year demo, resume project, and GitHub portfolio project

## Features

- Duplicate removal and missing value handling
- Text cleaning, stop word removal, and lightweight lemmatization
- Combined text feature built from important job posting fields
- Comparison of Logistic Regression, Linear SVM, Multinomial Naive Bayes, Random Forest, and optional XGBoost
- Stratified K-Fold cross validation
- Hyperparameter tuning using `GridSearchCV`
- Saved end-to-end model pipeline in `model/fake_job_detector.pkl`
- Multi-page Streamlit UI with modern dark styling

## Dataset

The project expects the dataset at `dataset/fake_job_postings.csv`.

- This workspace includes a compact offline demo dataset so the project runs immediately.
- For final submission, replace it with the Kaggle Fake Job Posting Prediction dataset using the same filename and rerun:

```bash
python train_model.py
```

## Folder Structure

```text
AI_Fake_Job_Posting_Detection/
|-- app.py
|-- train_model.py
|-- requirements.txt
|-- README.md
|-- dataset/
|   `-- fake_job_postings.csv
|-- notebook/
|   `-- Fake_Job_Posting_Detection.ipynb
|-- model/
|   `-- fake_job_detector.pkl
|-- assets/
|   |-- style.css
|   `-- logo.png
|-- pages/
|   |-- Dashboard.py
|   |-- Prediction.py
|   |-- Analytics.py
|   |-- Model_Performance.py
|   `-- About.py
|-- utils/
|   |-- preprocess.py
|   |-- predictor.py
|   `-- helper.py
`-- reports/
    `-- model_metrics.json
```

## Machine Learning Workflow

1. Load dataset and inspect schema
2. Remove duplicates and handle missing values
3. Clean and normalize text columns
4. Combine major text features into a single training feature
5. Convert text into TF-IDF vectors with unigrams and bigrams
6. Train multiple algorithms
7. Tune hyperparameters with `GridSearchCV`
8. Evaluate the best model using classification metrics, confusion matrix, ROC, and precision-recall curve
9. Save the final pipeline using Joblib
10. Use the pipeline in Streamlit for real-time predictions

## Algorithms Used

- Logistic Regression
- Linear SVM
- Multinomial Naive Bayes
- Random Forest Classifier
- XGBoost Classifier (optional if available)

## Cross Validation

The project uses Stratified K-Fold cross validation to improve model reliability by validating the model across balanced splits of the target classes. This reduces the chance of overfitting to a single train-test split.

## Hyperparameter Tuning

Each model is tuned using `GridSearchCV` with F1-score as the selection metric. The best-performing estimator is automatically selected and serialized for deployment.

## Installation

```bash
pip install -r requirements.txt
```

## Running the Project

Train or retrain the model:

```bash
python train_model.py
```

Launch the Streamlit app:

```bash
streamlit run app.py
```

## Streamlit Pages

- `Dashboard`: KPI cards, fraud percentage, and distribution visuals
- `Prediction`: input form, prediction label, confidence score, and recommendation
- `Analytics`: exploratory charts, missing value analysis, and word intelligence
- `Model_Performance`: model comparison, ROC, precision-recall curve, confusion matrix, and best parameters
- `About`: project explanation for viva and demonstration

## Sample Screenshots

- Dashboard screenshot placeholder
- Prediction screenshot placeholder
- Analytics screenshot placeholder
- Model performance screenshot placeholder

## Future Enhancements

- Use the full Kaggle dataset for stronger model generalization
- Add SHAP or LIME explainability
- Add PDF or CSV report export
- Deploy online using Streamlit Community Cloud or Render
- Introduce user authentication and prediction history

## Notes

- The included dataset is intentionally compact because this workspace does not contain the Kaggle CSV.
- The architecture is already aligned with the full dataset, so replacing the CSV and retraining is enough for a richer final project.
