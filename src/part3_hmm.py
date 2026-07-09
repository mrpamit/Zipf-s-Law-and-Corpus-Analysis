"""
==========================================================
IIT Jodhpur
Natural Language Understanding
Assignment 1

Part 3
Q8 - Hidden Markov Model for POS Tagging
Q9 - Viterbi Decoding
Q10 - Evaluation
==========================================================
"""

import os
import math
import random
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

import nltk
import pandas as pd
from nltk.corpus import brown

nltk.data.path.append("./nltk_data")

START_TOKEN = "<START>"
END_TOKEN = "<END>"
UNKNOWN_TOKEN = "<UNK>"


@dataclass
class HMMModel:
    tags: Set[str]
    vocab: Set[str]
    transition_probs: Dict[Tuple[str, str], float]
    emission_probs: Dict[Tuple[str, str], float]
    tag_counts: Counter
    smoothing: float


def load_tagged_sentences(tagset: str = "universal") -> List[List[Tuple[str, str]]]:
    """Load tagged sentences from the Brown corpus."""
    return brown.tagged_sents(tagset=tagset)


def preprocess_tagged_sentences(tagged_sentences: List[List[Tuple[str, str]]]) -> List[List[Tuple[str, str]]]:
    """Lowercase and filter non-alphabetical tokens."""
    cleaned_sentences = []

    for sentence in tagged_sentences:
        cleaned_sentence = []

        for word, tag in sentence:
            word = word.lower()

            if word.isalpha():
                cleaned_sentence.append((word, tag))

        if cleaned_sentence:
            cleaned_sentences.append(cleaned_sentence)

    return cleaned_sentences


def split_corpus(tagged_sentences: List[List[Tuple[str, str]]], train_ratio: float = 0.8, seed: int = 42):
    """Split corpus into training and test sets."""
    random.seed(seed)
    sentences = list(tagged_sentences)
    random.shuffle(sentences)

    split_index = int(len(sentences) * train_ratio)
    return sentences[:split_index], sentences[split_index:]


def build_hmm_model(tagged_sentences: List[List[Tuple[str, str]]], smoothing: float = 1.0) -> HMMModel:
    """Train a Hidden Markov Model from tagged sentences."""
    tags = set()
    vocab = set()
    transition_counts = Counter()
    emission_counts = Counter()
    tag_counts = Counter()

    for sentence in tagged_sentences:
        previous_tag = START_TOKEN
        tag_counts[START_TOKEN] += 1

        for word, tag in sentence:
            tags.add(tag)
            vocab.add(word)
            emission_counts[(tag, word)] += 1
            tag_counts[tag] += 1
            transition_counts[(previous_tag, tag)] += 1
            previous_tag = tag

        transition_counts[(previous_tag, END_TOKEN)] += 1

    transition_probs = compute_transition_probabilities(transition_counts, tags, smoothing)
    emission_probs = compute_emission_probabilities(emission_counts, tag_counts, vocab, smoothing)

    return HMMModel(
        tags=tags,
        vocab=vocab,
        transition_probs=transition_probs,
        emission_probs=emission_probs,
        tag_counts=tag_counts,
        smoothing=smoothing,
    )


def compute_transition_probabilities(transition_counts: Counter, tags: Set[str], smoothing: float) -> Dict[Tuple[str, str], float]:
    """Return transition probabilities with add-one smoothing."""
    transition_probs = {}
    source_states = set(tags)
    source_states.add(START_TOKEN)

    for source in source_states:
        total_transitions = sum(transition_counts[(source, target)] for target in tags)
        denominator = total_transitions + smoothing * len(tags)

        for target in tags:
            probability = (
                transition_counts.get((source, target), 0) + smoothing
            ) / denominator
            transition_probs[(source, target)] = probability

    return transition_probs


def compute_emission_probabilities(emission_counts: Counter, tag_counts: Counter, vocab: Set[str], smoothing: float) -> Dict[Tuple[str, str], float]:
    """Return emission probabilities with add-one smoothing and unknown handling."""
    emission_probs = {}
    vocab_size = len(vocab) + 1

    for tag in tag_counts:
        if tag == START_TOKEN:
            continue

        denominator = tag_counts[tag] + smoothing * vocab_size

        for word in vocab:
            emission_probs[(tag, word)] = (
                emission_counts.get((tag, word), 0) + smoothing
            ) / denominator

        emission_probs[(tag, UNKNOWN_TOKEN)] = smoothing / denominator

    return emission_probs


def viterbi(words: List[str], model: HMMModel) -> List[str]:
    """Decode the best tag sequence for a sentence using Viterbi."""
    if not words:
        return []

    tags = sorted(model.tags)
    sequence_length = len(words)

    viterbi_table = [dict() for _ in range(sequence_length)]
    backpointer = [dict() for _ in range(sequence_length)]

    def emission_probability(tag: str, word: str) -> float:
        if (tag, word) in model.emission_probs:
            return model.emission_probs[(tag, word)]
        return model.emission_probs[(tag, UNKNOWN_TOKEN)]

    def transition_probability(prev_tag: str, current_tag: str) -> float:
        return model.transition_probs.get((prev_tag, current_tag), 1e-12)

    for tag in tags:
        prob = math.log(transition_probability(START_TOKEN, tag)) + math.log(emission_probability(tag, words[0]))
        viterbi_table[0][tag] = prob
        backpointer[0][tag] = None

    for position in range(1, sequence_length):
        word = words[position]

        for current_tag in tags:
            best_score = -math.inf
            best_prev = None
            current_emission = emission_probability(current_tag, word)
            log_current_emission = math.log(current_emission)

            for previous_tag in tags:
                score = (
                    viterbi_table[position - 1][previous_tag]
                    + math.log(transition_probability(previous_tag, current_tag))
                    + log_current_emission
                )

                if score > best_score:
                    best_score = score
                    best_prev = previous_tag

            viterbi_table[position][current_tag] = best_score
            backpointer[position][current_tag] = best_prev

    final_tag = max(viterbi_table[-1].items(), key=lambda item: item[1])[0]
    predicted_tags = [final_tag]

    for position in range(sequence_length - 1, 0, -1):
        predicted_tags.insert(0, backpointer[position][predicted_tags[0]])

    return predicted_tags


def evaluate_hmm(test_sentences: List[List[Tuple[str, str]]], model: HMMModel) -> float:
    """Evaluate HMM accuracy on the test set."""
    total_tokens = 0
    correct_predictions = 0

    for sentence in test_sentences:
        words = [word for word, _ in sentence]
        gold_tags = [tag for _, tag in sentence]
        predicted_tags = viterbi(words, model)

        for gold, predicted in zip(gold_tags, predicted_tags):
            total_tokens += 1
            if gold == predicted:
                correct_predictions += 1

    return correct_predictions / total_tokens if total_tokens else 0.0


def save_hmm_output(model: HMMModel) -> None:
    """Save HMM transition and top emission probabilities."""
    os.makedirs("output/tables", exist_ok=True)

    transition_rows = []
    for (source, target), probability in sorted(
        model.transition_probs.items(),
        key=lambda item: item[1],
        reverse=True,
    ):
        transition_rows.append([source, target, probability])

    transition_df = pd.DataFrame(
        transition_rows,
        columns=["Previous Tag", "Current Tag", "Probability"],
    )
    transition_df.to_csv("output/tables/hmm_transition_probabilities.csv", index=False)

    emission_rows = []
    for (tag, word), probability in sorted(
        model.emission_probs.items(),
        key=lambda item: item[1],
        reverse=True,
    )[:300]:
        emission_rows.append([tag, word, probability])

    emission_df = pd.DataFrame(
        emission_rows,
        columns=["Tag", "Word", "Probability"],
    )
    emission_df.to_csv("output/tables/hmm_top_emission_probabilities.csv", index=False)

    print("\nHMM probability tables saved:")
    print("output/tables/hmm_transition_probabilities.csv")
    print("output/tables/hmm_top_emission_probabilities.csv")


def run_part3() -> None:
    print("=" * 60)
    print("PART 3 : HIDDEN MARKOV MODEL FOR POS TAGGING")
    print("=" * 60)

    tagged_sentences = load_tagged_sentences()
    print(f"Total Tagged Sentences (raw): {len(tagged_sentences)}")

    cleaned_sentences = preprocess_tagged_sentences(tagged_sentences)
    total_tokens = sum(len(sentence) for sentence in cleaned_sentences)
    print(f"Total Cleaned Tokens : {total_tokens}")

    train_sentences, test_sentences = split_corpus(cleaned_sentences)
    print(f"Training Sentences : {len(train_sentences)}")
    print(f"Test Sentences     : {len(test_sentences)}")

    model = build_hmm_model(train_sentences, smoothing=1.0)
    print(f"Unique Tags        : {len(model.tags)}")
    print(f"Vocabulary Size    : {len(model.vocab)}")

    save_hmm_output(model)

    accuracy = evaluate_hmm(test_sentences, model)

    print("\nHMM Evaluation")
    print("=" * 50)
    print(f"Tagging Accuracy on Test Set : {accuracy:.4%}")

    if test_sentences:
        sample_sentence = test_sentences[0]
        words = [word for word, _ in sample_sentence]
        gold_tags = [tag for _, tag in sample_sentence]
        predicted_tags = viterbi(words, model)

        print("\nSample Sentence")
        print("Words     :", words[:20])
        print("Gold Tags :", gold_tags[:20])
        print("Pred Tags :", predicted_tags[:20])

    print("\nPART 3 COMPLETED")


if __name__ == "__main__":
    run_part3()
