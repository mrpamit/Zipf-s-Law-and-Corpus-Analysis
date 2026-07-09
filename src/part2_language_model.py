"""
==========================================================
IIT Jodhpur
Natural Language Understanding
Assignment 1

Part 2
Q6 - Unigram Language Model
Q7 - Bigram Language Model
==========================================================
"""

import os
from collections import Counter

import pandas as pd

from preprocessing import get_clean_tokens


# ==========================================================
# QUESTION 6
# Build Unigram Model
# ==========================================================

def build_unigram(tokens):
    """
    Count every word in the corpus.
    """
    return Counter(tokens)


def unigram_probability(unigram_counts):
    """
    Compute unigram probabilities.
    """

    total_tokens = sum(unigram_counts.values())

    probabilities = {}

    for word, count in unigram_counts.items():

        probabilities[word] = count / total_tokens

    return probabilities


def save_unigram(probabilities):
    """
    Save unigram probabilities.
    """

    os.makedirs("output/tables", exist_ok=True)

    df = pd.DataFrame(
        probabilities.items(),
        columns=["Word", "Probability"]
    )

    df.sort_values(
        by="Probability",
        ascending=False,
        inplace=True
    )

    df.to_csv(
        "output/tables/unigram_probability.csv",
        index=False
    )

    print("\nUnigram table saved.")


# ==========================================================
# QUESTION 7
# Build Bigram Model
# ==========================================================

def build_bigram(tokens):
    """
    Build Bigram Counts.
    """

    bigrams = Counter()

    for i in range(len(tokens) - 1):

        pair = (
            tokens[i],
            tokens[i + 1]
        )

        bigrams[pair] += 1

    return bigrams


def bigram_probability(unigram_counts, bigram_counts):
    """
    Compute Bigram Probabilities.
    """

    probabilities = {}

    for (w1, w2), count in bigram_counts.items():

        probabilities[(w1, w2)] = (
            count /
            unigram_counts[w1]
        )

    return probabilities


def save_bigram(probabilities):
    """
    Save Bigram probabilities.
    """

    os.makedirs("output/tables", exist_ok=True)

    rows = []

    for pair, prob in probabilities.items():

        rows.append([
            pair[0],
            pair[1],
            prob
        ])

    df = pd.DataFrame(
        rows,
        columns=[
            "Word1",
            "Word2",
            "Probability"
        ]
    )

    df.sort_values(
        by="Probability",
        ascending=False,
        inplace=True
    )

    df.to_csv(
        "output/tables/bigram_probability.csv",
        index=False
    )

    print("Bigram table saved.")


# ==========================================================
# DRIVER FUNCTION
# ==========================================================

def run_part2():

    print("=" * 60)
    print("PART 2 : LANGUAGE MODELS")
    print("=" * 60)

    tokens = get_clean_tokens()

    # ------------------------------------------------------
    # QUESTION 6
    # ------------------------------------------------------

    print("\nQUESTION 6 : UNIGRAM MODEL\n")

    unigram = build_unigram(tokens)

    unigram_prob = unigram_probability(unigram)

    save_unigram(unigram_prob)

    print("\nTop 20 Unigrams\n")

    sorted_unigrams = sorted(
        unigram_prob.items(),
        key=lambda x: x[1],
        reverse=True
    )

    for word, prob in sorted_unigrams[:20]:

        print(
            f"{word:<20}{prob:.6f}"
        )

    print("\nQ6 COMPLETED")

    # ------------------------------------------------------
    # QUESTION 7
    # ------------------------------------------------------

    print("\nQUESTION 7 : BIGRAM MODEL\n")

    bigram_counts = build_bigram(tokens)

    bigram_prob = bigram_probability(
        unigram,
        bigram_counts
    )

    save_bigram(bigram_prob)

    print("\nTop 20 Bigrams\n")

    sorted_bigrams = sorted(
        bigram_prob.items(),
        key=lambda x: x[1],
        reverse=True
    )

    for pair, prob in sorted_bigrams[:20]:

        print(
            f"{pair[0]:<15}"
            f"{pair[1]:<15}"
            f"{prob:.6f}"
        )

    print("\nQ7 COMPLETED")

    print("\nOutput Generated")

    print("output/")
    print("│")
    print("└── tables/")
    print("      ├── unigram_probability.csv")
    print("      └── bigram_probability.csv")
    # ==========================================================
# QUESTION 8
# TRIGRAM LANGUAGE MODEL
# ==========================================================

def build_trigram(tokens):
    """
    Build Trigram Counts.
    """

    trigrams = Counter()

    for i in range(len(tokens) - 2):

        triple = (
            tokens[i],
            tokens[i + 1],
            tokens[i + 2]
        )

        trigrams[triple] += 1

    return trigrams


def trigram_probability(bigram_counts, trigram_counts):
    """
    Compute Trigram Probabilities.
    """

    probabilities = {}

    for (w1, w2, w3), count in trigram_counts.items():

        denominator = bigram_counts[(w1, w2)]

        if denominator > 0:

            probabilities[(w1, w2, w3)] = (
                count / denominator
            )

    return probabilities


def save_trigram(probabilities):
    """
    Save Trigram probabilities.
    """

    os.makedirs("output/tables", exist_ok=True)

    rows = []

    for triple, prob in probabilities.items():

        rows.append([
            triple[0],
            triple[1],
            triple[2],
            prob
        ])

    df = pd.DataFrame(
        rows,
        columns=[
            "Word1",
            "Word2",
            "Word3",
            "Probability"
        ]
    )

    df.sort_values(
        by="Probability",
        ascending=False,
        inplace=True
    )

    df.to_csv(
        "output/tables/trigram_probability.csv",
        index=False
    )

    print("\nTrigram table saved.")
    # ==========================================================
# QUESTION 8
# ==========================================================

print("\n")
print("=" * 60)
print("QUESTION 8 : TRIGRAM MODEL")
print("=" * 60)

trigram_counts = build_trigram(tokens)

trigram_prob = trigram_probability(
    bigram_counts,
    trigram_counts
)

save_trigram(trigram_prob)

print("\nTop 20 Trigrams\n")

sorted_trigrams = sorted(
    trigram_prob.items(),
    key=lambda x: x[1],
    reverse=True
)

for triple, prob in sorted_trigrams[:20]:

    print(
        f"{triple[0]:<12}"
        f"{triple[1]:<12}"
        f"{triple[2]:<12}"
        f"{prob:.6f}"
    )

print("\n")
print("=" * 60)
print("Q8 COMPLETED")
print("✔ Trigram Language Model")
print("✔ Trigram Probability Table")
print("=" * 60)
# ==========================================================
# QUESTION 9
# LAPLACE SMOOTHING
# ==========================================================

def laplace_bigram_probability(unigram_counts,
                               bigram_counts):
    """
    Compute Laplace-smoothed bigram probabilities.
    """

    vocabulary_size = len(unigram_counts)

    probabilities = {}

    for (w1, w2), count in bigram_counts.items():

        numerator = count + 1

        denominator = (
            unigram_counts[w1]
            + vocabulary_size
        )

        probabilities[(w1, w2)] = (
            numerator / denominator
        )

    return probabilities


def save_laplace(probabilities):
    """
    Save Laplace-smoothed probabilities.
    """

    os.makedirs("output/tables", exist_ok=True)

    rows = []

    for pair, prob in probabilities.items():

        rows.append([
            pair[0],
            pair[1],
            prob
        ])

    df = pd.DataFrame(
        rows,
        columns=[
            "Word1",
            "Word2",
            "Laplace Probability"
        ]
    )

    df.sort_values(
        by="Laplace Probability",
        ascending=False,
        inplace=True
    )

    df.to_csv(
        "output/tables/laplace_bigram.csv",
        index=False
    )

    print("\nLaplace Bigram table saved.")
    # ==========================================================
# QUESTION 9
# ==========================================================

print("\n")
print("=" * 60)
print("QUESTION 9 : LAPLACE SMOOTHING")
print("=" * 60)

laplace_prob = laplace_bigram_probability(
    unigram,
    bigram_counts
)

save_laplace(laplace_prob)

print("\nTop 20 Laplace Smoothed Bigrams\n")

sorted_laplace = sorted(
    laplace_prob.items(),
    key=lambda x: x[1],
    reverse=True
)

for pair, prob in sorted_laplace[:20]:

    print(
        f"{pair[0]:<15}"
        f"{pair[1]:<15}"
        f"{prob:.6f}"
    )

print("\n")
print("=" * 60)
print("Q9 COMPLETED")
print("✔ Laplace Smoothing")
print("✔ Smoothed Bigram Table")
print("=" * 60)
# ==========================================================
# QUESTION 10
# SENTENCE PROBABILITY & PERPLEXITY
# ==========================================================

def sentence_probability(sentence, bigram_prob):
    """
    Compute sentence probability using the bigram model.
    """

    probability = 1.0

    words = sentence.lower().split()

    for i in range(len(words) - 1):

        pair = (words[i], words[i + 1])

        probability *= bigram_prob.get(pair, 1e-10)

    return probability


def perplexity(sentence, bigram_prob):
    """
    Compute sentence perplexity.
    """

    words = sentence.lower().split()

    log_probability = 0

    for i in range(len(words) - 1):

        pair = (words[i], words[i + 1])

        probability = bigram_prob.get(pair, 1e-10)

        log_probability += math.log(probability)

    return math.exp(
        -log_probability /
        max(len(words) - 1, 1)
    )
# ==========================================================
# QUESTION 10
# ==========================================================

print("\n")
print("=" * 60)
print("QUESTION 10 : SENTENCE PROBABILITY")
print("=" * 60)

sentences = [

    "the quick brown fox",

    "the united states",

    "this is a good book",

    "natural language processing",

    "artificial intelligence is powerful"

]

results = []

for sentence in sentences:

    probability = sentence_probability(
        sentence,
        laplace_prob
    )

    ppl = perplexity(
        sentence,
        laplace_prob
    )

    results.append([

        sentence,

        probability,

        ppl

    ])

    print("\nSentence :")

    print(sentence)

    print(f"Probability : {probability:.12f}")

    print(f"Perplexity  : {ppl:.4f}")
    # ==========================================================
# QUESTION 10
# ==========================================================

print("\n")
print("=" * 60)
print("QUESTION 10 : SENTENCE PROBABILITY")
print("=" * 60)

sentences = [

    "the quick brown fox",

    "the united states",

    "this is a good book",

    "natural language processing",

    "artificial intelligence is powerful"

]

results = []

for sentence in sentences:

    probability = sentence_probability(
        sentence,
        laplace_prob
    )

    ppl = perplexity(
        sentence,
        laplace_prob
    )

    results.append([

        sentence,

        probability,

        ppl

    ])

    print("\nSentence :")

    print(sentence)

    print(f"Probability : {probability:.12f}")

    print(f"Perplexity  : {ppl:.4f}")
    df = pd.DataFrame(

    results,

    columns=[

        "Sentence",

        "Probability",

        "Perplexity"

    ]

)

df.to_csv(

    "output/tables/perplexity_results.csv",

    index=False

)

print("\nPerplexity results saved.")

# ==========================================================
# MAIN
# ==========================================================

if __name__ == "__main__":

    run_part2()