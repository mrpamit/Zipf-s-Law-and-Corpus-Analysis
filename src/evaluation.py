"""
==========================================================
evaluation.py

Evaluation Functions

IIT Jodhpur
Natural Language Understanding
==========================================================
"""

import math
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# ==========================================================
# CLASSIFICATION METRICS
# ==========================================================

def evaluate_classification(true_labels,
                            predicted_labels):
    """
    Compute evaluation metrics.
    """

    accuracy = accuracy_score(
        true_labels,
        predicted_labels
    )

    precision = precision_score(
        true_labels,
        predicted_labels,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        true_labels,
        predicted_labels,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        true_labels,
        predicted_labels,
        average="weighted",
        zero_division=0
    )

    return {

        "Accuracy": accuracy,

        "Precision": precision,

        "Recall": recall,

        "F1 Score": f1

    }


# ==========================================================
# PRINT METRICS
# ==========================================================

def print_metrics(metrics):

    print("\n")
    print("=" * 60)
    print("EVALUATION METRICS")
    print("=" * 60)

    for key, value in metrics.items():

        print(f"{key:<15}: {value:.4f}")


# ==========================================================
# CONFUSION MATRIX
# ==========================================================

def compute_confusion(true_labels,
                      predicted_labels):

    return confusion_matrix(
        true_labels,
        predicted_labels
    )


# ==========================================================
# SAVE CONFUSION MATRIX
# ==========================================================

def save_confusion_matrix(matrix,
                          labels):

    df = pd.DataFrame(
        matrix,
        index=labels,
        columns=labels
    )

    df.to_csv(
        "output/tables/confusion_matrix.csv"
    )

    print("\nConfusion Matrix Saved.")


# ==========================================================
# SENTENCE PERPLEXITY
# ==========================================================

def compute_perplexity(probabilities):
    """
    Compute perplexity from a list of probabilities.
    """

    log_probability = 0

    N = len(probabilities)

    for p in probabilities:

        if p <= 0:

            p = 1e-10

        log_probability += math.log(p)

    return math.exp(
        -log_probability / N
    )


# ==========================================================
# SENTENCE PROBABILITY
# ==========================================================

def compute_sentence_probability(probabilities):

    probability = 1

    for p in probabilities:

        probability *= p

    return probability


# ==========================================================
# PRINT SUMMARY
# ==========================================================

def print_summary(title):

    print("\n")
    print("=" * 70)
    print(title)
    print("=" * 70)


# ==========================================================
# SAVE METRICS
# ==========================================================

def save_metrics(metrics):

    df = pd.DataFrame(

        metrics.items(),

        columns=[
            "Metric",
            "Value"
        ]

    )

    df.to_csv(

        "output/tables/evaluation_metrics.csv",

        index=False

    )

    print("\nEvaluation Metrics Saved.")