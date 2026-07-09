"""
==========================================================
visualization.py

All plotting functions for Assignment 1
==========================================================
"""

import os
import matplotlib.pyplot as plt


# ==========================================================
# Q2 : ZIPF PLOT
# ==========================================================

def plot_zipf(log_rank, log_freq, model):
    """
    Plot Zipf's Law graph.
    """

    os.makedirs("output/figures", exist_ok=True)

    plt.figure(figsize=(10, 6))

    plt.scatter(
        log_rank,
        log_freq,
        s=5,
        alpha=0.5,
        label="Corpus Words"
    )

    predicted = model.predict(
        log_rank.reshape(-1, 1)
    )

    plt.plot(
        log_rank,
        predicted,
        color="red",
        linewidth=2,
        label="Regression Line"
    )

    plt.xlabel("log(Rank)")
    plt.ylabel("log(Frequency)")
    plt.title("Zipf's Law")

    plt.grid(True)
    plt.legend()

    plt.savefig(
        "output/figures/zipf_plot.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    print("\nZipf plot saved successfully.")


# ==========================================================
# Q4 : TTR Plot
# ==========================================================

def plot_ttr(results):
    """
    Plot Type-Token Ratio vs Corpus Size.
    """

    os.makedirs("output/figures", exist_ok=True)

    corpus_sizes = [item[0] for item in results]
    ttr_values = [item[1] for item in results]

    plt.figure(figsize=(8, 6))

    plt.plot(
        corpus_sizes,
        ttr_values,
        marker="o",
        linewidth=2
    )

    plt.xlabel("Corpus Size")
    plt.ylabel("Type-Token Ratio")
    plt.title("TTR vs Corpus Size")

    plt.grid(True)

    plt.savefig(
        "output/figures/ttr_plot.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    print("\nTTR plot saved successfully.")
def plot_mattr(scores):

    import os

    os.makedirs("output/figures", exist_ok=True)

    plt.figure(figsize=(10,6))

    plt.plot(
        scores,
        linewidth=1
    )

    plt.xlabel("Sliding Window")

    plt.ylabel("MATTR")

    plt.title("Moving Average Type Token Ratio")

    plt.grid(True)

    plt.savefig(
        "output/figures/mattr_plot.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    print("MATTR Plot Saved.")