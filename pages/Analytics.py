from collections import Counter

import pandas as pd
import plotly.express as px
import streamlit as st

from app import load_css
from utils.helper import get_analysis_frames, load_dataset
from utils.preprocess import preprocess_dataframe

try:
    from wordcloud import WordCloud
    import matplotlib.pyplot as plt

    WORDCLOUD_AVAILABLE = True
except Exception:
    WORDCLOUD_AVAILABLE = False


def top_words(series: pd.Series, top_n: int = 15) -> pd.DataFrame:
    tokens = " ".join(series).split()
    counts = Counter(tokens)
    return pd.DataFrame(counts.most_common(top_n), columns=["word", "count"])


def render_wordcloud(text: str, title: str) -> None:
    if WORDCLOUD_AVAILABLE:
        fig, ax = plt.subplots(figsize=(10, 4))
        cloud = WordCloud(width=900, height=400, background_color="#0c1424", colormap="viridis").generate(text)
        ax.imshow(cloud, interpolation="bilinear")
        ax.axis("off")
        ax.set_title(title)
        st.pyplot(fig, clear_figure=True)
    else:
        token_df = top_words(pd.Series([text]))
        fig = px.bar(token_df, x="word", y="count", title=f"{title} (Fallback Top Words)")
        st.plotly_chart(fig, use_container_width=True)


st.set_page_config(page_title="Analytics", page_icon="📈", layout="wide")
load_css()

df = load_dataset()
processed = preprocess_dataframe(df)
frames = get_analysis_frames(df)

st.title("Analytics")
st.caption("Exploratory data analysis of fraudulent and genuine job postings.")

col1, col2 = st.columns(2)
with col1:
    education_fig = px.bar(
        frames["required_education_distribution"],
        x="required_education",
        y="count",
        title="Education Distribution",
        color="count",
        color_continuous_scale="Blues",
    )
    education_fig.update_layout(xaxis_tickangle=-25)
    st.plotly_chart(education_fig, use_container_width=True)
with col2:
    experience_fig = px.bar(
        frames["required_experience_distribution"],
        x="required_experience",
        y="count",
        title="Experience Distribution",
        color="count",
        color_continuous_scale="Aggrnyl",
    )
    experience_fig.update_layout(xaxis_tickangle=-25)
    st.plotly_chart(experience_fig, use_container_width=True)

function_fig = px.bar(
    frames["function_distribution"],
    x="function",
    y="count",
    title="Function Distribution",
    color="count",
    color_continuous_scale="Teal",
)
function_fig.update_layout(xaxis_tickangle=-30)
st.plotly_chart(function_fig, use_container_width=True)

st.markdown("### Word Intelligence")
genuine_text = " ".join(processed.loc[processed["fraudulent"] == 0, "combined_text"])
fake_text = " ".join(processed.loc[processed["fraudulent"] == 1, "combined_text"])

left, right = st.columns(2)
with left:
    render_wordcloud(genuine_text, "Word Cloud for Genuine Jobs")
with right:
    render_wordcloud(fake_text, "Word Cloud for Fake Jobs")

st.markdown("### Missing Values by Feature")
missing_df = pd.DataFrame(
    {"feature": df.columns, "missing_values": [int(df[column].isna().sum()) for column in df.columns]}
)
missing_fig = px.bar(
    missing_df,
    x="feature",
    y="missing_values",
    title="Missing Value Analysis",
    color="missing_values",
    color_continuous_scale="Sunset",
)
missing_fig.update_layout(xaxis_tickangle=-35)
st.plotly_chart(missing_fig, use_container_width=True)
