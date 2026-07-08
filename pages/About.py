import streamlit as st

from app import load_css


st.set_page_config(page_title="About", page_icon="ℹ️", layout="wide")
load_css()

st.title("About")
st.caption("Project summary for viva, demonstration, and portfolio presentation.")

st.markdown(
    """
    <div class="glass-card">
        <h3>Project Overview</h3>
        <p>
            This project detects fake job postings using NLP preprocessing, TF-IDF vectorization,
            and supervised machine learning. It is designed as a beginner-friendly college mini project
            with modular Python code, a Streamlit user interface, and notebook-based documentation.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("### Workflow Diagram")
st.markdown(
    """
    1. Load job posting dataset
    2. Clean text fields and combine important features
    3. Convert text into TF-IDF vectors
    4. Train and compare multiple ML algorithms
    5. Tune hyperparameters using GridSearchCV
    6. Evaluate the best model and save the final pipeline
    7. Serve predictions through a Streamlit application
    """
)

st.markdown("### Algorithms Used")
st.write("Logistic Regression, Linear SVM, Multinomial Naive Bayes, Random Forest, and optional XGBoost.")

st.markdown("### Technology Stack")
st.write("Python, Pandas, NumPy, Scikit-learn, Streamlit, Plotly, Matplotlib, Seaborn, Joblib.")

st.markdown("### Developer Notes")
st.info(
    "The bundled dataset is a compact offline demo. For final evaluation, replace it with the Kaggle dataset at the same path and rerun `python train_model.py`."
)
