"""
==========================================================
utils.py

Common utility functions
==========================================================
"""

import os
import pandas as pd


# ==========================================================
# CREATE DIRECTORY
# ==========================================================

def create_directory(path):
    """
    Create a directory if it does not exist.
    """

    os.makedirs(path, exist_ok=True)


# ==========================================================
# SAVE DATAFRAME
# ==========================================================

def save_dataframe(df, filename):
    """
    Save a pandas DataFrame as CSV.
    """

    create_directory("output/tables")

    filepath = os.path.join(
        "output",
        "tables",
        filename
    )

    df.to_csv(
        filepath,
        index=False
    )

    print(f"\nSaved: {filepath}")


# ==========================================================
# PRINT TITLE
# ==========================================================

def print_title(title):

    print("\n")
    print("=" * 70)
    print(title)
    print("=" * 70)


# ==========================================================
# PRINT SUBTITLE
# ==========================================================

def print_subtitle(title):

    print("\n")
    print("-" * 50)
    print(title)
    print("-" * 50)


# ==========================================================
# PRINT KEY VALUE
# ==========================================================

def print_key_value(key, value):

    print(f"{key:<30}: {value}")


# ==========================================================
# SAVE DICTIONARY
# ==========================================================

def save_dictionary(dictionary,
                    filename,
                    columns):

    create_directory("output/tables")

    rows = []

    for key, value in dictionary.items():

        if isinstance(key, tuple):

            rows.append(list(key) + [value])

        else:

            rows.append([key, value])

    df = pd.DataFrame(
        rows,
        columns=columns
    )

    df.to_csv(
        os.path.join(
            "output",
            "tables",
            filename
        ),
        index=False
    )

    print(f"\nSaved: output/tables/{filename}")


# ==========================================================
# SORT DICTIONARY
# ==========================================================

def sort_dictionary(dictionary):

    return sorted(
        dictionary.items(),
        key=lambda x: x[1],
        reverse=True
    )


# ==========================================================
# TOP N ITEMS
# ==========================================================

def top_n(dictionary, n=10):

    return sort_dictionary(dictionary)[:n]


# ==========================================================
# BOTTOM N ITEMS
# ==========================================================

def bottom_n(dictionary, n=10):

    return sort_dictionary(dictionary)[-n:]


# ==========================================================
# CALCULATE ACCURACY
# ==========================================================

def accuracy(correct,
             total):

    if total == 0:
        return 0

    return correct / total


# ==========================================================
# SAFE LOG
# ==========================================================

def safe_log(x):

    import math

    if x <= 0:

        return math.log(1e-10)

    return math.log(x)