import pandas as pd
import plotly.express as px
import streamlit as st

from utils.helper import get_analysis_frames, load_dataset, read_metrics_report
from app import load_css


st.set_page_config(page_title="Dashboard", page_icon="📊", layout="wide")
load_css()

df = load_dataset()
report = read_metrics_report()
frames = get_analysis_frames(df)

total_records = len(df)
fake_jobs = int(df["fraudulent"].sum())
genuine_jobs = total_records - fake_jobs
fraud_percentage = round((fake_jobs / total_records) * 100, 2)
accuracy = report["test_metrics"]["accuracy"] * 100

st.title("Dashboard")
st.caption("High-level view of the dataset and trained model.")

cols = st.columns(5)
metrics = [
    ("Total Records", total_records),
    ("Genuine Jobs", genuine_jobs),
    ("Fake Jobs", fake_jobs),
    ("Fraud Percentage", f"{fraud_percentage}%"),
    ("Model Accuracy", f"{accuracy:.2f}%"),
]
for column, (label, value) in zip(cols, metrics):
    column.markdown(
        f'<div class="metric-card"><span>{label}</span><h3>{value}</h3></div>',
        unsafe_allow_html=True,
    )

col1, col2 = st.columns(2)
with col1:
    fig = px.pie(
        frames["target_distribution"],
        names="label",
        values="count",
        title="Target Class Distribution",
        color="label",
        color_discrete_map={0: "#45c4b0", 1: "#ff6b6b"},
    )
    st.plotly_chart(fig, use_container_width=True)
with col2:
    logo_fig = px.bar(
        frames["logo_distribution"],
        x="has_company_logo",
        y="count",
        title="Company Logo Analysis",
        color="count",
        color_continuous_scale="Tealgrn",
    )
    st.plotly_chart(logo_fig, use_container_width=True)

col3, col4 = st.columns(2)
with col3:
    tele_fig = px.bar(
        frames["telecommuting_distribution"],
        x="telecommuting",
        y="count",
        title="Telecommuting Analysis",
        color="count",
        color_continuous_scale="Sunsetdark",
    )
    st.plotly_chart(tele_fig, use_container_width=True)
with col4:
    industry_fig = px.bar(
        frames["industry_distribution"],
        x="industry",
        y="count",
        title="Top Industries",
        color="count",
        color_continuous_scale="Viridis",
    )
    industry_fig.update_layout(xaxis_tickangle=-30)
    st.plotly_chart(industry_fig, use_container_width=True)

st.markdown("### Dataset Snapshot")
st.dataframe(df.head(10), use_container_width=True)

st.markdown("### Dataset Health")
health_df = pd.DataFrame(
    {
        "Metric": ["Missing Values", "Duplicate Records", "Cross Validation Folds"],
        "Value": [
            int(df.isna().sum().sum()),
            int(df.duplicated().sum()),
            report["cross_validation"]["folds"],
        ],
    }
)
st.table(health_df)
