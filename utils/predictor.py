from pathlib import Path
from typing import Dict

import pandas as pd

from utils.helper import MODEL_PATH, load_trained_artifact
from utils.preprocess import preprocess_dataframe


def _risk_from_probability(probability: float) -> str:
    if probability >= 0.75:
        return "High"
    if probability >= 0.45:
        return "Medium"
    return "Low"


def _recommendation(label: str, probability: float) -> str:
    if label == "Fake Job":
        return "Avoid sharing personal documents until the employer is verified through trusted sources."
    if probability >= 0.4:
        return "Proceed carefully and verify the company profile, benefits, and contact details before applying."
    return "This posting appears legitimate, but standard due diligence is still recommended."


def load_prediction_artifact(model_path: Path = MODEL_PATH) -> Dict[str, object]:
    return load_trained_artifact(model_path)


def predict_job_posting(input_data: Dict[str, str], model_path: Path = MODEL_PATH) -> Dict[str, object]:
    artifact = load_prediction_artifact(model_path)
    pipeline = artifact["pipeline"]

    input_df = pd.DataFrame([input_data])
    processed_df = preprocess_dataframe(input_df)
    combined_text = processed_df["combined_text"]

    predicted_class = int(pipeline.predict(combined_text)[0])
    if hasattr(pipeline, "predict_proba"):
        fraud_probability = float(pipeline.predict_proba(combined_text)[0][1])
    else:
        fraud_probability = float(predicted_class)

    confidence = fraud_probability if predicted_class == 1 else 1 - fraud_probability
    label = "Fake Job" if predicted_class == 1 else "Genuine Job"

    return {
        "prediction": label,
        "confidence_score": round(confidence * 100, 2),
        "fraud_probability": round(fraud_probability * 100, 2),
        "recommendation": _recommendation(label, fraud_probability),
        "risk_indicator": _risk_from_probability(fraud_probability),
    }
