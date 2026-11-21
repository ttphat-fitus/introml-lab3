"""Classification metrics for benchmark result artifacts."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score


def classification_metrics(
    targets: np.ndarray,
    scores: np.ndarray,
    class_names: list[str],
) -> dict[str, Any]:
    predictions = np.asarray(scores).argmax(axis=1)
    labels = list(range(len(class_names)))
    report = classification_report(
        targets,
        predictions,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    per_class = {
        name: {
            "precision": float(report[name]["precision"]),
            "recall": float(report[name]["recall"]),
            "f1": float(report[name]["f1-score"]),
            "support": int(report[name]["support"]),
        }
        for name in class_names
    }
    matrix = confusion_matrix(targets, predictions, labels=labels)
    return {
        "top1_accuracy": float(accuracy_score(targets, predictions)),
        "mean_per_class_accuracy": float(balanced_accuracy_score(targets, predictions)),
        "macro_f1": float(f1_score(targets, predictions, labels=labels, average="macro", zero_division=0)),
        "per_class": per_class,
        "confusion_matrix": matrix.astype(int).tolist(),
        "predictions": predictions.astype(int).tolist(),
    }
