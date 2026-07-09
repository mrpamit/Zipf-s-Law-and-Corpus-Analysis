from src.part1_zipf import run_part1
from src.part2_language_model import run_part2
from src.part3_hmm import run_part3

def main():
    print("=" * 60)
    print("IIT Jodhpur - Assignment 1")
    print("=" * 60)

    run_part1()
    run_part2()
    run_part3()

    print("Assignment Completed Successfully!")
    # ==========================================================
# QUESTION 12
# VITERBI ALGORITHM
# ==========================================================

def viterbi(sentence,
            transition_prob,
            emission_prob,
            tags):
    """
    Predict POS tags using the Viterbi Algorithm.
    """

    import math

    sentence = [word.lower() for word in sentence]

    tags = list(tags)

    V = []
    backpointer = []

    # -------------------------------
    # Initialization
    # -------------------------------

    V.append({})
    backpointer.append({})

    for tag in tags:

        trans = transition_prob.get(
            ("<START>", tag),
            1e-10
        )

        emit = emission_prob.get(
            (tag, sentence[0]),
            1e-10
        )

        V[0][tag] = math.log(trans) + math.log(emit)

        backpointer[0][tag] = None

    # -------------------------------
    # Recursion
    # -------------------------------

    for t in range(1, len(sentence)):

        V.append({})
        backpointer.append({})

        for current_tag in tags:

            best_score = float("-inf")
            best_previous = None

            for previous_tag in tags:

                transition = transition_prob.get(
                    (previous_tag, current_tag),
                    1e-10
                )

                emission = emission_prob.get(
                    (current_tag, sentence[t]),
                    1e-10
                )

                score = (
                    V[t-1][previous_tag]
                    + math.log(transition)
                    + math.log(emission)
                )

                if score > best_score:

                    best_score = score
                    best_previous = previous_tag

            V[t][current_tag] = best_score

            backpointer[t][current_tag] = best_previous

    return V, backpointer

if __name__ == "__main__":
    main()