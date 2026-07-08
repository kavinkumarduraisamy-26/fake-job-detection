import streamlit as st

from app import load_css
from utils.predictor import predict_job_posting


st.set_page_config(page_title="Prediction", page_icon="🔎", layout="wide")
load_css()

st.title("Prediction")
st.caption("Enter the job details below to estimate whether the posting is genuine or fake.")

defaults = {
    "pred_title": "",
    "pred_company_profile": "",
    "pred_description": "",
    "pred_requirements": "",
    "pred_benefits": "",
    "pred_industry": "",
    "pred_employment_type": "Full-time",
    "pred_required_education": "Bachelor's Degree",
    "pred_required_experience": "Entry level",
}

for key, value in defaults.items():
    st.session_state.setdefault(key, value)

if st.button("Clear"):
    for key, value in defaults.items():
        st.session_state[key] = value
    st.rerun()

with st.form("prediction_form", clear_on_submit=False):
    col1, col2 = st.columns(2)
    with col1:
        title = st.text_input("Job Title", placeholder="Example: Data Analyst", key="pred_title")
        company_profile = st.text_area("Company Profile", height=140, key="pred_company_profile")
        description = st.text_area("Description", height=180, key="pred_description")
        requirements = st.text_area("Requirements", height=140, key="pred_requirements")
    with col2:
        benefits = st.text_area("Benefits", height=120, key="pred_benefits")
        industry = st.text_input("Industry", placeholder="Example: Information Technology", key="pred_industry")
        employment_type = st.selectbox(
            "Employment Type",
            ["Full-time", "Part-time", "Contract", "Internship"],
            key="pred_employment_type",
        )
        education = st.selectbox(
            "Education",
            ["High School or equivalent", "Bachelor's Degree", "Master's Degree", "PhD", "Unknown"],
            key="pred_required_education",
        )
        experience = st.selectbox(
            "Experience",
            ["Not Applicable", "Internship", "Entry level", "Associate", "Mid-Senior level", "Director"],
            key="pred_required_experience",
        )

    predict_clicked = st.form_submit_button("Predict")

if predict_clicked:
    if not title.strip() or not description.strip() or not requirements.strip():
        st.error("Please fill in at least the title, description, and requirements fields.")
    else:
        input_payload = {
            "title": "",
            "company_profile": "",
            "description": "",
            "requirements": "",
            "benefits": "",
            "industry": "",
            "employment_type": "Full-time",
            "required_education": "Bachelor's Degree",
            "required_experience": "Entry level",
        } | {
            "title": title,
            "company_profile": company_profile,
            "description": description,
            "requirements": requirements,
            "benefits": benefits,
            "industry": industry,
            "employment_type": employment_type,
            "required_education": education,
            "required_experience": experience,
        }

        with st.spinner("Running the fraud detection pipeline..."):
            result = predict_job_posting(input_payload)

        label_color = "#ff6b6b" if result["prediction"] == "Fake Job" else "#45c4b0"
        st.markdown(
            f"""
            <div class="glass-card">
                <h3>Prediction Result</h3>
                <p><strong>Prediction:</strong> <span style="color:{label_color};">{result["prediction"]}</span></p>
                <p><strong>Confidence Score:</strong> {result["confidence_score"]}%</p>
                <p><strong>Fraud Probability:</strong> {result["fraud_probability"]}%</p>
                <p><strong>Risk Indicator:</strong> {result["risk_indicator"]}</p>
                <p><strong>Recommendation:</strong> {result["recommendation"]}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.progress(min(result["fraud_probability"] / 100, 1.0), text="Fraud Probability")
