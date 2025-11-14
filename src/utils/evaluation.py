# src/utils/evaluation.py

from __future__ import annotations

from typing import Dict, Any, List, Tuple

import numpy as np
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_recall_fscore_support,
)


def evaluate_predictions(
    y_true: List[str],
    y_pred: List[str],
    labels: List[str] | None = None,
) -> Dict[str, Any]:
    """
    Compute common classification metrics.
    """
    if labels is None:
        labels = sorted(set(y_true) | set(y_pred))

    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    report = classification_report(
        y_true, y_pred, labels=labels, zero_division=0
    )

    return {
        "accuracy": acc,
        "precision_per_class": dict(zip(labels, precision)),
        "recall_per_class": dict(zip(labels, recall)),
        "f1_per_class": dict(zip(labels, f1)),
        "support_per_class": dict(zip(labels, support)),
        "confusion_matrix": cm,
        "labels": labels,
        "classification_report": report,
    }


def pretty_print_eval(metrics: Dict[str, Any]) -> None:
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print("\nClassification Report:")
    print(metrics["classification_report"])
    print("\nConfusion Matrix (rows=true, cols=pred):")
    print(metrics["confusion_matrix"])