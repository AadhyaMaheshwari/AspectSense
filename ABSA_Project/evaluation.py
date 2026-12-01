# Metrics: accuracy, precision, recall, macro F1 and weighted F1.

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, f1_score,
                             confusion_matrix)
import config


# All the metrics in one dictionary.
def compute_metrics(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=config.LABELS,
                                                 average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y_true, y_pred), "precision": p, "recall": r,
            "macro_f1": f, "weighted_f1": f1_score(y_true, y_pred, labels=config.LABELS,
                                                     average="weighted", zero_division=0)}


# Precision, recall and F1 for each class.
def per_class_report(y_true, y_pred):
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=config.LABELS, zero_division=0)
    return pd.DataFrame({"class": config.LABELS, "precision": p, "recall": r, "f1": f, "support": s})


# Confusion matrix.
def confusion(y_true, y_pred):
    return confusion_matrix(y_true, y_pred, labels=config.LABELS)


# The same metrics, but only for sentences whose graph has a negation cue.
def negated_subset_metrics(y_true, y_pred, has_neg):
    m = np.asarray(has_neg, bool)
    if m.sum() < 5:
        return {"neg_n": int(m.sum()), "neg_accuracy": np.nan, "neg_macro_f1": np.nan}
    mm = compute_metrics(np.asarray(y_true)[m], np.asarray(y_pred)[m])
    return {"neg_n": int(m.sum()), "neg_accuracy": mm["accuracy"], "neg_macro_f1": mm["macro_f1"]}
