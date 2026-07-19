# Natural Language Understanding – Assignment 1

**Course:** Natural Language Understanding  
**Programme:** M.Tech in Artificial Intelligence  
**Institute:** Indian Institute of Technology Jodhpur  
**Student:** Amit Prakash  
**Roll Number:** G25AIT1228  

---

## Project Overview

This repository contains the implementation of **Assignment-1** for the Natural Language Understanding (NLU) course. The assignment focuses on statistical Natural Language Processing (NLP) techniques using the **Brown Corpus** from the Natural Language Toolkit (NLTK).

The project covers:

- Corpus preprocessing
- Zipf's Law verification
- Word frequency analysis
- Type–Token Ratio (TTR)
- Moving Average Type–Token Ratio (MATTR)
- Unigram Language Model
- Bigram Language Model
- Trigram Language Model
- Laplace Smoothing
- Perplexity Evaluation
- Random Sentence Generation
- Hidden Markov Model (HMM)
- Viterbi Algorithm
- Part-of-Speech (POS) Tagging
- Model Evaluation

---

# Repository Structure

```
Assignment1_NLU/
│
├── src/
│   ├── part1_zipf.py
│   ├── part2_language_model.py
│   ├── part3_hmm.py
│   ├── preprocessing.py
│   ├── utils.py
│   ├── evaluation.py
│   └── visualization.py
│
├── output/
│   ├── zipf_plot.png
│   ├── top10_words.csv
│   ├── top20_words.csv
│   ├── bottom20_words.csv
│   ├── unigram_probabilities.csv
│   ├── bigram_probabilities.csv
│   ├── trigram_probabilities.csv
│   ├── perplexity_results.csv
│   ├── generated_sentences.txt
│   └── confusion_matrix.png
│
├── report/
│   ├── iitj.tex
│   └── report.pdf
│
├── requirements.txt
└── README.md
```

---

# Dataset

- **Corpus:** Brown Corpus
- **Source:** Natural Language Toolkit (NLTK)
- **Language:** English
- **Documents:** 500
- **Categories:** 15
- **Approximate Tokens:** 1.16 Million

---

# Software Requirements

- Python 3.12
- Visual Studio Code
- Git
- GitHub
- Overleaf (LaTeX)

---

# Python Libraries

Install dependencies using:

```bash
pip install -r requirements.txt
```

Main libraries:

- nltk
- numpy
- pandas
- matplotlib
- scikit-learn

---

# Project Execution

Run each module individually.

### Part 1

```bash
python src/part1_zipf.py
```

### Part 2

```bash
python src/part2_language_model.py
```

### Part 3

```bash
python src/part3_hmm.py
```

---

# Experimental Outputs

The project generates:

- Zipf Plot
- Top-10 Words
- Top-20 Words
- Bottom-20 Words
- Unigram Probabilities
- Bigram Probabilities
- Trigram Probabilities
- Perplexity Results
- Generated Sentences
- Confusion Matrix

All generated files are stored inside the **output/** directory.

---

# Techniques Implemented

- Statistical NLP
- Maximum Likelihood Estimation (MLE)
- Zipf's Law
- TTR
- MATTR
- Unigram Model
- Bigram Model
- Trigram Model
- Laplace Smoothing
- Hidden Markov Model
- Viterbi Algorithm
- POS Tagging
- Perplexity Evaluation

---

# References

1. Daniel Jurafsky and James H. Martin, *Speech and Language Processing*.
2. Steven Bird, Ewan Klein and Edward Loper, *Natural Language Processing with Python*.
3. Christopher D. Manning and Hinrich Schütze, *Foundations of Statistical Natural Language Processing*.
4. Brown Corpus, Brown University.
5. NLTK Documentation.

---

## Author

**Amit Prakash**

M.Tech – Artificial Intelligence

Indian Institute of Technology Jodhpur

GitHub: https://github.com/<your-github-username>

---

## License

This repository is intended for academic purposes as part of the **Natural Language Understanding** coursework at **Indian Institute of Technology Jodhpur**.
