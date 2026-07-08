import json
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC

from utils.preprocess import TextPreprocessor, preprocess_dataframe

try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None

ROOT_DIR = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT_DIR / "dataset" / "fake_job_postings.csv"
MODEL_PATH = ROOT_DIR / "model" / "fake_job_detector.pkl"
REPORT_PATH = ROOT_DIR / "reports" / "model_metrics.json"


def load_dataset(dataset_path: Path = DATASET_PATH) -> pd.DataFrame:
    return pd.read_csv(dataset_path)


def get_dataset_overview(df: pd.DataFrame) -> Dict[str, object]:
    return {
        "shape": df.shape,
        "columns": list(df.columns),
        "dtypes": {column: str(dtype) for column, dtype in df.dtypes.items()},
        "missing_values": df.isnull().sum().to_dict(),
        "duplicate_records": int(df.duplicated().sum()),
        "target_distribution": df["fraudulent"].value_counts().to_dict() if "fraudulent" in df.columns else {},
    }


def get_analysis_frames(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    processed = preprocess_dataframe(df)
    frames = {
        "target_distribution": processed["fraudulent"].value_counts().rename_axis("label").reset_index(name="count"),
        "logo_distribution": processed["has_company_logo"].value_counts().rename_axis("has_company_logo").reset_index(name="count"),
        "telecommuting_distribution": processed["telecommuting"].value_counts().rename_axis("telecommuting").reset_index(name="count"),
    }

    for column in ["industry", "required_education", "required_experience", "function"]:
        frames[f"{column}_distribution"] = (
            processed[column].value_counts().head(10).rename_axis(column).reset_index(name="count")
            if column in processed.columns
            else pd.DataFrame(columns=[column, "count"])
        )
    return frames


def _build_model_candidates() -> Dict[str, Tuple[object, dict]]:
    calibrated_svm = CalibratedClassifierCV(LinearSVC(), cv=3)

    candidates = {
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, class_weight="balanced"),
            {
                "model__C": [0.5, 1.0, 2.0],
                "model__solver": ["liblinear", "lbfgs"],
            },
        ),
        "Linear SVM": (
            calibrated_svm,
            {
                "model__estimator__C": [0.5, 1.0, 2.0],
            },
        ),
        "Multinomial Naive Bayes": (
            MultinomialNB(),
            {
                "model__alpha": [0.5, 1.0, 1.5],
            },
        ),
        "Random Forest": (
            RandomForestClassifier(
                n_estimators=200,
                random_state=42,
                class_weight="balanced",
            ),
            {
                "model__max_depth": [None, 10, 20],
                "model__min_samples_split": [2, 4],
            },
        ),
    }

    if XGBClassifier is not None:
        candidates["XGBoost"] = (
            XGBClassifier(
                eval_metric="logloss",
                random_state=42,
                n_estimators=200,
                max_depth=4,
                learning_rate=0.1,
            ),
            {
                "model__max_depth": [3, 4],
                "model__learning_rate": [0.05, 0.1],
            },
        )
    return candidates


def build_pipeline(model) -> Pipeline:
    return Pipeline(
        steps=[
            ("text_preprocessor", TextPreprocessor()),
            (
                "tfidf",
                TfidfVectorizer(
                    stop_words="english",
                    max_features=10000,
                    ngram_range=(1, 2),
                ),
            ),
            ("model", model),
        ]
    )


def _probabilities(model: Pipeline, X_test: pd.Series) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X_test)[:, 1]
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X_test)
        scores = np.asarray(scores)
        return 1 / (1 + np.exp(-scores))
    predictions = model.predict(X_test)
    return np.asarray(predictions, dtype=float)


def train_and_evaluate(dataset_path: Path = DATASET_PATH) -> Dict[str, object]:
    raw_df = load_dataset(dataset_path)
    processed_df = preprocess_dataframe(raw_df)

    X = processed_df["combined_text"]
    y = processed_df["fraudulent"].astype(int)

    class_counts = y.value_counts()
    min_class_count = int(class_counts.min())
    cv_splits = max(2, min(5, min_class_count))

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    comparison_results = []
    best_search = None
    best_name = None
    best_score = -np.inf

    for model_name, (model, params) in _build_model_candidates().items():
        pipeline = build_pipeline(model)
        cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=params,
            scoring="f1",
            cv=cv,
            n_jobs=1,
        )
        search.fit(X_train, y_train)

        best_pipeline = search.best_estimator_
        predictions = best_pipeline.predict(X_test)
        probabilities = _probabilities(best_pipeline, X_test)

        model_result = {
            "model": model_name,
            "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
            "precision": round(float(precision_score(y_test, predictions, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, predictions, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, predictions, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4) if len(np.unique(y_test)) > 1 else 0.0,
            "best_params": search.best_params_,
            "best_cv_score": round(float(search.best_score_), 4),
        }
        comparison_results.append(model_result)

        if search.best_score_ > best_score:
            best_score = search.best_score_
            best_search = search
            best_name = model_name

    final_model = best_search.best_estimator_
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
    cv_scores = cross_val_score(final_model, X, y, cv=cv, scoring="accuracy", n_jobs=1)

    y_pred = final_model.predict(X_test)
    y_proba = _probabilities(final_model, X_test)
    conf_matrix = confusion_matrix(y_test, y_pred)
    class_report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_proba)

    artifact = {
        "model_name": best_name,
        "pipeline": final_model,
        "trained_on": len(processed_df),
        "dataset_overview": get_dataset_overview(raw_df),
        "comparison_results": comparison_results,
        "cross_validation": {
            "scores": [round(float(score), 4) for score in cv_scores],
            "mean_accuracy": round(float(np.mean(cv_scores)), 4),
            "std_accuracy": round(float(np.std(cv_scores)), 4),
            "folds": cv_splits,
        },
        "test_metrics": {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4) if len(np.unique(y_test)) > 1 else 0.0,
        },
        "classification_report": class_report,
        "confusion_matrix": conf_matrix.tolist(),
        "roc_curve": {
            "fpr": [round(float(value), 6) for value in fpr],
            "tpr": [round(float(value), 6) for value in tpr],
        },
        "precision_recall_curve": {
            "precision": [round(float(value), 6) for value in precision_curve],
            "recall": [round(float(value), 6) for value in recall_curve],
        },
        "best_params": best_search.best_params_,
    }
    return artifact


def save_training_outputs(artifact: Dict[str, object]) -> None:
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(artifact, MODEL_PATH)

    serializable_report = {
        "model_name": artifact["model_name"],
        "trained_on": artifact["trained_on"],
        "dataset_overview": artifact["dataset_overview"],
        "comparison_results": artifact["comparison_results"],
        "cross_validation": artifact["cross_validation"],
        "test_metrics": artifact["test_metrics"],
        "classification_report": artifact["classification_report"],
        "confusion_matrix": artifact["confusion_matrix"],
        "roc_curve": artifact["roc_curve"],
        "precision_recall_curve": artifact["precision_recall_curve"],
        "best_params": artifact["best_params"],
    }
    REPORT_PATH.write_text(json.dumps(serializable_report, indent=2), encoding="utf-8")


def load_trained_artifact(model_path: Path = MODEL_PATH) -> Dict[str, object]:
    return joblib.load(model_path)


def read_metrics_report(report_path: Path = REPORT_PATH) -> Dict[str, object]:
    return json.loads(report_path.read_text(encoding="utf-8"))
