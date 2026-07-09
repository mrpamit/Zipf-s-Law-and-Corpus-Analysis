"""

Loads the Brown corpus and performs basic preprocessing.
"""

import nltk
from nltk.corpus import brown

# Add the local nltk_data folder 
nltk.data.path.append("./nltk_data")


def load_words():
    """
    Load all words from the Brown corpus.
    """
    return brown.words()


def load_sentences():
    """
    Load all sentences from the Brown corpus.
    """
    return brown.sents()


def preprocess_tokens(tokens):
    """
    Convert tokens to lowercase and remove non-alphabetic tokens.
    """
    cleaned = []

    for token in tokens:
        token = token.lower()

        if token.isalpha():
            cleaned.append(token)

    return cleaned


def get_clean_tokens():
    """
    Return cleaned corpus tokens.
    """
    words = load_words()
    return preprocess_tokens(words)


if __name__ == "__main__":
    tokens = get_clean_tokens()

    print("Total Tokens :", len(tokens))
    print("First 20 Tokens:")
    print(tokens[:20])