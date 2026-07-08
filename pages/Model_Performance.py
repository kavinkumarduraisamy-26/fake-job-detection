import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app import load_css
from utils.helper import read_metrics_report


st.set_page_config(page_title="Model Performance", page_icon="🧠", layout="wide")
load_css()

report = read_metrics_report()
comparison_df = pd.DataFrame(report["comparison_results"])

st.title("Model Performance")
st.caption("Comparison, tuning, and evaluation details for the final fraud detection pipeline.")

st.markdown("### Model Comparison")
st.dataframe(comparison_df, use_container_width=True)

metric_cols = st.columns(5)
for column, (label, value) in zip(metric_cols, report["test_metrics"].items()):
    column.markdown(
        f'<div class="metric-card"><span>{label.replace("_", " ").title()}</span><h3>{value}</h3></div>',
        unsafe_allow_html=True,
    )

score_fig = px.bar(
    comparison_df.melt(id_vars="model", value_vars=["accuracy", "precision", "recall", "f1_score", "roc_auc"]),
    x="model",
    y="value",
    color="variable",
    barmode="group",
    title="Algorithm Comparison",
)
st.plotly_chart(score_fig, use_container_width=True)

roc_fig = go.Figure()
roc_fig.add_trace(
    go.Scatter(
        x=report["roc_curve"]["fpr"],
        y=report["roc_curve"]["tpr"],
        mode="lines",
        name="ROC Curve",
    )
)
roc_fig.add_trace(
    go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Baseline", line={"dash": "dash"})
)
roc_fig.update_layout(title="ROC Curve", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")

pr_fig = go.Figure()
pr_fig.add_trace(
    go.Scatter(
        x=report["precision_recall_curve"]["recall"],
        y=report["precision_recall_curve"]["precision"],
        mode="lines",
        name="Precision-Recall Curve",
    )
)
pr_fig.update_layout(title="Precision-Recall Curve", xaxis_title="Recall", yaxis_title="Precision")

left, right = st.columns(2)
with left:
    st.plotly_chart(roc_fig, use_container_width=True)
with right:
    st.plotly_chart(pr_fig, use_container_width=True)

st.markdown("### Confusion Matrix")
confusion_df = pd.DataFrame(report["confusion_matrix"], columns=["Predicted Genuine", "Predicted Fake"])
confusion_df.index = ["Actual Genuine", "Actual Fake"]
heatmap = px.imshow(
    confusion_df,
    text_auto=True,
    color_continuous_scale="Tealgrn",
    title="Confusion Matrix Heatmap",
)
st.plotly_chart(heatmap, use_container_width=True)

st.markdown("### Cross Validation")
cv_data = report["cross_validation"]
st.write(
    f"Stratified K-Fold ({cv_data['folds']} folds) improves reliability by validating the model across multiple balanced data splits."
)
st.write(f"Scores: {cv_data['scores']}")
st.write(f"Mean Accuracy: {cv_data['mean_accuracy']}")
st.write(f"Standard Deviation: {cv_data['std_accuracy']}")

st.markdown("### Best Hyperparameters")
st.json(report["best_params"])
