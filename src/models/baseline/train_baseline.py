# src/models/baseline/train_baseline.py

import argparse
import os
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from src.preprocessing.arabic_normalization import batch_clean_text


def build_baseline_pipeline() -> Pipeline:
    """
    Build a sklearn Pipeline:
    [cleaning] -> [TF-IDF] -> [LinearSVC]
    """
    clean_transformer = FunctionTransformer(
        batch_clean_text,
        validate=False  # because we pass in a 1D array of texts
    )

    tfidf = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),     # unigrams + bigrams
        min_df=3,               # ignore very rare tokens
        max_df=0.9,             # ignore extremely common tokens
        sublinear_tf=True       # use 1 + log(tf)
        # You can also set max_features (e.g., 50000) if memory is a concern
    )

    clf = LinearSVC(
        class_weight="balanced",  # handle label imbalance
        random_state=42
    )

    pipeline = Pipeline(
        steps=[
            ("clean", clean_transformer),
            ("tfidf", tfidf),
            ("clf", clf),
        ]
    )

    return pipeline


def load_dataset(
    csv_path: str,
    text_col: str = "text",
    label_col: str = "label",
) -> Tuple[pd.Series, pd.Series]:
    df = pd.read_csv(csv_path)
    if text_col not in df.columns or label_col not in df.columns:
        raise ValueError(
            f"CSV must contain '{text_col}' and '{label_col}' columns. "
            f"Found columns: {list(df.columns)}"
        )
    texts = df[text_col].astype(str)
    labels = df[label_col].astype(str)
    return texts, labels


def train_and_evaluate(
    csv_path: str,
    model_out_path: str,
    text_col: str = "text",
    label_col: str = "label",
    test_size: float = 0.2,
    random_state: int = 42,
):
    print(f"[INFO] Loading dataset from {csv_path} ...")
    X, y = load_dataset(csv_path, text_col=text_col, label_col=label_col)

    print("[INFO] Dataset size:", len(X))
    print("[INFO] Label distribution:")
    print(y.value_counts())

    print("[INFO] Splitting train/validation ...")
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    print("[INFO] Building baseline pipeline ...")
    pipeline = build_baseline_pipeline()

    print("[INFO] Training baseline model ...")
    pipeline.fit(X_train, y_train)

    print("[INFO] Evaluating on validation set ...")
    y_pred = pipeline.predict(X_val)

    acc = accuracy_score(y_val, y_pred)
    print(f"\n[RESULT] Accuracy: {acc:.4f}")

    print("\n[RESULT] Classification report:")
    print(classification_report(y_val, y_pred, digits=4))

    print("\n[RESULT] Confusion matrix (rows=true, cols=pred):")
    print(confusion_matrix(y_val, y_pred))

    # Ensure output directory exists
    os.makedirs(os.path.dirname(model_out_path), exist_ok=True)

    print(f"[INFO] Saving trained model pipeline to {model_out_path} ...")
    joblib.dump(pipeline, model_out_path)

    print("[INFO] Done. Model ready for inference.")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train baseline Arabic fake news classifier (TF-IDF + LinearSVC)."
    )
    parser.add_argument(
        "--csv_path",
        type=str,
        required=True,
        help="Path to labeled CSV file (must contain text + label columns).",
    )
    parser.add_argument(
        "--model_out",
        type=str,
        default="data/models/baseline.joblib",
        help="Where to save the trained sklearn pipeline.",
    )
    parser.add_argument(
        "--text_col",
        type=str,
        default="text",
        help="Name of the text column in the CSV.",
    )
    parser.add_argument(
        "--label_col",
        type=str,
        default="label",
        help="Name of the label column in the CSV.",
    )
    parser.add_argument(
        "--test_size",
        type=float,
        default=0.2,
        help="Validation split size ratio.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_and_evaluate(
        csv_path=args.csv_path,
        model_out_path=args.model_out,
        text_col=args.text_col,
        label_col=args.label_col,
        test_size=args.test_size,
    )