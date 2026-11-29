"""Metrics used throughout: accuracy, macro-F1, confusion matrix and per-class recall."""
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score  # noqa: F401 (re-exported)

from . import config


def scores(y_true, y_pred):
    return {"acc": accuracy_score(y_true, y_pred), "macro_f1": f1_score(y_true, y_pred, average="macro")}


def per_class_recall(y_true, y_pred, labels):
    cm = confusion_matrix(y_true, y_pred, labels=range(config.N_CLASSES))
    return {f"recall_{lab}": cm[i, i] / max(cm[i].sum(), 1) for i, lab in enumerate(labels)}


def normalized_confusion(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=range(config.N_CLASSES))
    return cm, cm / np.maximum(cm.sum(1, keepdims=True), 1)
