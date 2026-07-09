"""



Part 1
Q1 - Word Frequency Analysis
Q2 - Zipf's Law
Q3 - Top 20 & Bottom 20 Words
==========================================================
"""
from utils import (
    print_title,
    save_dataframe
)
from utils import (
    print_title,
    safe_log
)
from utils import (
    print_title,
    accuracy
)
import os
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from preprocessing import get_clean_tokens
from visualization import plot_zipf



# --------------------------------------------------------
# Q1
# --------------------------------------------------------

def compute_word_frequencies(tokens):
    """
    Count the frequency of every word.
    """
    return Counter(tokens)


def top_n_words(frequencies, n=10):
    """
    Return top n words.
    """
    return frequencies.most_common(n)


def save_top10_table(top10):

    os.makedirs("output/tables", exist_ok=True)

    df = pd.DataFrame(
        top10,
        columns=["Word", "Frequency"]
    )

    df.to_csv(
        "output/tables/top10_words.csv",
        index=False
    )

    print("\nTop-10 table saved.")
    print("output/tables/top10_words.csv")


# --------------------------------------------------------
# Q2
# --------------------------------------------------------

def zipf_analysis(frequencies):

    freq_values = sorted(
        frequencies.values(),
        reverse=True
    )

    ranks = np.arange(
        1,
        len(freq_values) + 1
    )

    log_rank = np.log(ranks)
    log_freq = np.log(freq_values)

    model = LinearRegression()

    model.fit(
        log_rank.reshape(-1, 1),
        log_freq
    )

    slope = model.coef_[0]
    intercept = model.intercept_

    print("\n")
    print("=" * 50)
    print("ZIPF REGRESSION RESULTS")
    print("=" * 50)

    print(f"Slope     : {slope:.4f}")
    print(f"Intercept : {intercept:.4f}")

    return log_rank, log_freq, model


# --------------------------------------------------------
# Q3
# --------------------------------------------------------

def top_bottom_20_words(frequencies):

    sorted_words = sorted(
        frequencies.items(),
        key=lambda x: x[1],
        reverse=True
    )

    top20 = sorted_words[:20]

    bottom20 = sorted_words[-20:]

    return top20, bottom20


def save_top20_table(top20):

    os.makedirs("output/tables", exist_ok=True)

    df = pd.DataFrame(
        top20,
        columns=["Word", "Frequency"]
    )

    df.to_csv(
        "output/tables/top20_words.csv",
        index=False
    )

    print("\nTop-20 table saved.")


def save_bottom20_table(bottom20):

    os.makedirs("output/tables", exist_ok=True)

    df = pd.DataFrame(
        bottom20,
        columns=["Word", "Frequency"]
    )

    df.to_csv(
        "output/tables/bottom20_words.csv",
        index=False
    )

    print("Bottom-20 table saved.")


# --------------------------------------------------------
# RUN PART 1
# --------------------------------------------------------

def run_part1():

    print("=" * 60)
    print("PART 1 : ZIPF'S LAW & CORPUS ANALYSIS")
    print("=" * 60)

    tokens = get_clean_tokens()

    print(f"\nTotal Tokens : {len(tokens)}")

    frequencies = compute_word_frequencies(tokens)

    print(f"Unique Words : {len(frequencies)}")

    # -----------------------
    # Q1
    # -----------------------

    top10 = top_n_words(
        frequencies,
        n=10
    )

    print("\nTop 10 Words\n")

    for i, (word, freq) in enumerate(top10, start=1):

        print(
            f"{i:2d}. {word:<15} {freq}"
        )

    save_top10_table(top10)

    # -----------------------
    # Q2
    # -----------------------

    log_rank, log_freq, model = zipf_analysis(
        frequencies
    )

    plot_zipf(
        log_rank,
        log_freq,
        model
    )
        # -----------------------
    # Q3
    # -----------------------

    top20, bottom20 = top_bottom_20_words(
        frequencies
    )

    print("\n")
    print("=" * 50)
    print("TOP 20 WORDS")
    print("=" * 50)

    for i, (word, freq) in enumerate(top20, start=1):

        print(
            f"{i:2d}. {word:<20} {freq}"
        )

    print("\n")
    print("=" * 50)
    print("BOTTOM 20 WORDS")
    print("=" * 50)

    for i, (word, freq) in enumerate(bottom20, start=1):

        print(
            f"{i:2d}. {word:<20} {freq}"
        )

    save_top20_table(top20)

    save_bottom20_table(bottom20)
    # --------------------------------------------------------
# Q4 : Type Token Ratio
# --------------------------------------------------------

def compute_ttr(tokens):
    """
    Compute Type-Token Ratio (TTR).
    """

    total_tokens = len(tokens)
    total_types = len(set(tokens))

    return total_types / total_tokens


def compute_ttr_progressive(tokens):
    """
    Compute TTR for different corpus sizes.
    """

    corpus_sizes = [
        10000,
        50000,
        100000,
        500000,
        len(tokens)
    ]

    results = []

    print("\n")
    print("=" * 60)
    print("QUESTION 4 : TYPE TOKEN RATIO")
    print("=" * 60)

    for size in corpus_sizes:

        sample = tokens[:size]

        ttr = compute_ttr(sample)

        results.append((size, ttr))

        print(f"{size:>10} Tokens   TTR = {ttr:.4f}")

    return results
    # ==========================================================
# QUESTION 5 : MOVING AVERAGE TYPE TOKEN RATIO (MATTR)
# ==========================================================

def compute_mattr(tokens, window_size=500):
    """
    Compute Moving Average Type-Token Ratio (MATTR).
    """

    mattr_scores = []

    for i in range(len(tokens) - window_size + 1):

        window = tokens[i:i + window_size]

        types = len(set(window))

        mattr = types / window_size

        mattr_scores.append(mattr)

    return mattr_scores


def average_mattr(tokens, window_size=500):
    """
    Compute average MATTR.
    """

    scores = compute_mattr(tokens, window_size)

    return sum(scores) / len(scores)
    # ==========================================================
# QUESTION 5
# ==========================================================

print("\n")
print("=" * 60)
print("QUESTION 5")
print("=" * 60)

mattr_scores = compute_mattr(tokens)

average_score = average_mattr(tokens)

print(f"Average MATTR : {average_score:.4f}")

plot_mattr(mattr_scores)

print("\n")
print("=" * 60)
print("Q5 COMPLETED")
print("✔ Moving Average Type Token Ratio")
print("✔ MATTR Plot Generated")
print("=" * 60)

    print("\n")
    print("=" * 60)
    print("Q1 COMPLETED")
    print("✔ Word Frequency Analysis")
    print("=" * 60)

    print("=" * 60)
    print("Q2 COMPLETED")
    print("✔ Zipf Regression")
    print("✔ Zipf Plot Generated")
    print("=" * 60)

    print("=" * 60)
    print("Q3 COMPLETED")
    print("✔ Top-20 Words")
    print("✔ Bottom-20 Words")
    print("=" * 60)

    print("\nOutput Files Generated\n")

    print("output/")
    print("│")
    print("├── figures/")
    print("│     └── zipf_plot.png")
    print("│")
    print("└── tables/")
    print("      ├── top10_words.csv")
    print("      ├── top20_words.csv")
    print("      └── bottom20_words.csv")

   


if __name__ == "__main__":

    run_part1()