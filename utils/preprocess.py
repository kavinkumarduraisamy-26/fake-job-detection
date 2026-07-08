import html
import re
import string
from typing import Iterable, List

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

IMPORTANT_TEXT_COLUMNS = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits",
    "industry",
    "function",
    "employment_type",
    "required_experience",
    "required_education",
]

_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
_HTML_PATTERN = re.compile(r"<.*?>")
_EXTRA_SPACE_PATTERN = re.compile(r"\s+")
_NUMBER_PATTERN = re.compile(r"\d+")
_PUNCT_TRANSLATOR = str.maketrans("", "", string.punctuation)

try:
    from nltk.stem import WordNetLemmatizer

    _LEMMATIZER = WordNetLemmatizer()
except Exception:
    _LEMMATIZER = None


def _safe_text(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return str(value)


def _simple_lemma(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 3 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s"):
        return token[:-1]
    return token


def clean_text(text: object, remove_stopwords: bool = True, lemmatize: bool = True) -> str:
    text = _safe_text(text)
    text = html.unescape(text)
    text = text.lower()
    text = _HTML_PATTERN.sub(" ", text)
    text = _URL_PATTERN.sub(" ", text)
    text = text.translate(_PUNCT_TRANSLATOR)
    text = _NUMBER_PATTERN.sub(" ", text)
    text = _EXTRA_SPACE_PATTERN.sub(" ", text).strip()

    tokens = []
    for token in text.split():
        if remove_stopwords and token in ENGLISH_STOP_WORDS:
            continue
        if lemmatize:
            if _LEMMATIZER is not None:
                try:
                    token = _LEMMATIZER.lemmatize(token)
                except LookupError:
                    token = _simple_lemma(token)
            else:
                token = _simple_lemma(token)
        tokens.append(token)
    return " ".join(tokens)


def combine_text_columns(df: pd.DataFrame, columns: Iterable[str] = IMPORTANT_TEXT_COLUMNS) -> pd.Series:
    prepared_columns: List[pd.Series] = []
    for column in columns:
        if column in df.columns:
            prepared_columns.append(df[column].fillna("").astype(str))
        else:
            prepared_columns.append(pd.Series([""] * len(df), index=df.index))

    combined = pd.concat(prepared_columns, axis=1).agg(" ".join, axis=1)
    return combined.apply(clean_text)


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    processed = df.copy()
    processed = processed.drop_duplicates().reset_index(drop=True)

    text_columns = [column for column in IMPORTANT_TEXT_COLUMNS if column in processed.columns]
    categorical_columns = [
        "location",
        "department",
        "salary_range",
        "industry",
        "function",
        "employment_type",
        "required_experience",
        "required_education",
    ]
    binary_columns = ["telecommuting", "has_company_logo", "has_questions"]

    for column in text_columns:
        processed[column] = processed[column].fillna("")

    for column in categorical_columns:
        if column in processed.columns:
            processed[column] = processed[column].fillna("Unknown")

    for column in binary_columns:
        if column in processed.columns:
            processed[column] = processed[column].fillna(0).astype(int)

    processed["combined_text"] = combine_text_columns(processed, text_columns)
    return processed


class TextPreprocessor(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if isinstance(X, pd.Series):
            return X.fillna("").astype(str).apply(clean_text).tolist()
        if isinstance(X, pd.DataFrame) and "combined_text" in X.columns:
            return X["combined_text"].fillna("").astype(str).apply(clean_text).tolist()
        return pd.Series(X).fillna("").astype(str).apply(clean_text).tolist()
