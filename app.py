from pathlib import Path

import streamlit as st

from utils.helper import DATASET_PATH, REPORT_PATH

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"


def load_css() -> None:
    css_file = ASSETS_DIR / "style.css"
    if css_file.exists():
        st.markdown(f"<style>{css_file.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(
        page_title="AI Fake Job Posting Detection",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    load_css()

    logo_path = ASSETS_DIR / "logo.png"
    if logo_path.exists():
        st.sidebar.image(str(logo_path), use_container_width=True)
    st.sidebar.markdown("## AI Fake Job Detector")
    st.sidebar.caption("Navigate using the built-in Streamlit pages menu.")
    st.sidebar.info(
        "Recommended flow: Dashboard -> Prediction -> Analytics -> Model Performance -> About"
    )

    st.title("AI-Based Fake Job Posting Detection System")
    st.caption("College mini project built with NLP, TF-IDF, and supervised machine learning.")

    col1, col2 = st.columns([1.6, 1])
    with col1:
        st.markdown(
            """
            <div class="glass-card">
                <h3>Project Overview</h3>
                <p>
                    This application identifies whether a job posting appears genuine or fraudulent using
                    a text preprocessing pipeline, TF-IDF vectorization, and a tuned machine learning model.
                </p>
                <p>
                    The bundled dataset in this workspace is a compact offline demo so the application can run
                    immediately. Replacing it with the Kaggle dataset in the same CSV path will retrain the project
                    on the full dataset without changing the codebase.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"""
            <div class="glass-card accent-card">
                <h3>Quick Status</h3>
                <p><strong>Dataset:</strong> <code>{DATASET_PATH.name}</code></p>
                <p><strong>Metrics Report:</strong> <code>{REPORT_PATH.name}</code></p>
                <p><strong>Theme:</strong> Dark dashboard with custom CSS</p>
                <p><strong>Workflow:</strong> Preprocess -> Vectorize -> Compare -> Tune -> Predict</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Included Modules")
    cols = st.columns(4)
    cards = [
        ("Dashboard", "Dataset KPIs, fraud percentage, and distribution charts."),
        ("Prediction", "Interactive form with confidence score and risk indicator."),
        ("Analytics", "EDA views, word frequency visuals, and fraud exploration."),
        ("Model Performance", "Comparison table, cross-validation, ROC, and confusion matrix."),
    ]
    for column, (title, description) in zip(cols, cards):
        column.markdown(
            f"""
            <div class="metric-card">
                <h4>{title}</h4>
                <p>{description}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.success("The project is ready to explore. Use the page navigation in the sidebar to move through the demo.")


if __name__ == "__main__":
    main()
