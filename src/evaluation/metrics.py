"""Metrics for CoAT/RuATD.

Official metric is plain accuracy. We additionally report macro-F1 and
per-class precision/recall so we can do error analysis without re-running
predictions.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


def compute_metrics(eval_pred: Any) -> dict[str, float]:
    """HF Trainer-compatible compute_metrics.

    Args:
        eval_pred: an ``EvalPrediction`` (or tuple of (logits, labels)).
    """
    if hasattr(eval_pred, "predictions"):
        logits = eval_pred.predictions
        labels = eval_pred.label_ids
    else:
        logits, labels = eval_pred
    if isinstance(logits, tuple):  # some models return tuple (logits, hidden, ...)
        logits = logits[0]
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro", zero_division=0.0),
        "f1_weighted": f1_score(labels, preds, average="weighted", zero_division=0.0),
    }


def detailed_report(
    labels: np.ndarray,
    preds: np.ndarray,
    target_names: list[str] | None = None,
) -> dict[str, Any]:
    """Full report dict for logging into the Overleaf table.

    Returns the classification report (as dict), the confusion matrix and
    the headline metrics.
    """
    report = classification_report(
        labels,
        preds,
        target_names=target_names,
        digits=4,
        zero_division=0.0,
        output_dict=True,
    )
    cm = confusion_matrix(labels, preds).tolist()
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro", zero_division=0.0),
        "report": report,
        "confusion_matrix": cm,
    }
