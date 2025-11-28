# labs

# Google DeepMind: Train a Small Language Model (Challenge Lab)

**Lab ID:** GSP531  
**Platform:** Google Cloud Skills Boost  
**Author:** [Saikrishna/Savage4696]  
**Status:** Completed

## 📖 Project Overview

This repository contains the solution and implementation details for the **Google DeepMind: Train a Small Language Model** challenge lab. The project focuses on the foundational steps required to build Large Language Models (LLMs) from scratch.

Instead of simply fine-tuning a pre-existing model, this lab involves building the core components of a language model pipeline: a custom tokenizer, a probabilistic n-gram model for text generation, and a data preparation pipeline for training a Transformer-based model. The work is performed on an **Arabic stories dataset**, adding a layer of complexity regarding character encoding and tokenization.

## 🎯 Key Objectives

The project is divided into four primary technical tasks:

1.  **Environment Setup:** Configuring the Python environment and loading the raw text dataset.
2.  **Tokenization:** Building a character-level tokenizer to convert raw text into numerical tokens and back.
3.  **N-Gram Modeling:** Implementing a statistical language model to generate text based on probability distributions.
4.  **Data Preparation for Transformers:** Creating the complex input/target pairs (sequences and masks) required to train a modern Transformer neural network.

## 🛠️ Technical Stack & Libraries

* **Language:** Python 3.x
* **Environment:** Jupyter Notebook (Google Colab / Vertex AI Workbench)
* **Key Libraries:**
    * `NumPy`: For efficient array manipulation and mathematical operations.
    * `Matplotlib` / `Seaborn` (Optional): For visualizing data distributions.
    * `Collections`: For statistical counting in the N-Gram model.

## 📂 Repository Structure

```text
├── gdm_challenge_lab.ipynb   # Main notebook containing all task implementations
├── README.md                 # Project documentation
└── data/                     # (Optional) Directory for dataset samples if saved locally
````

## 📝 Implementation Details

### Task 1: Data Loading & Helper Functions

  * **Objective:** Load the Arabic stories dataset and define utility functions.
  * **Key Components:**
      * Importing necessary Python libraries.
      * Loading the raw text file (Arabic script).

### Task 2: Character Tokenizer

  * **Objective:** Create a class to handle the conversion between text and integers. Unlike word-level tokenizers (like BERT), this uses a character-level approach, which is simpler but results in longer sequence lengths.
  * **Key Functions:**
      * `character_tokenize(text)`: Iterates through the input string and maps every character to a unique integer ID.
      * `join_text(tokens)`: Reconstructs the original string from a list of token IDs.

### Task 3: N-Gram Text Generator

  * **Objective:** Build a simple probabilistic model that predicts the next character based on the previous $n-1$ characters.
  * **Key Functions:**
      * `generate_text_from_ngram_model(n, text, length, sampling_mode)`:
          * **Greedy Sampling:** Always chooses the character with the highest probability.
          * **Random Sampling:** Samples the next character based on the probability distribution (temperature sampling).

### Task 4: Transformer Data Preparation

  * **Objective:** Format the data for a modern Deep Learning model. Transformers require data in specific "batches" of sequences.
  * **Key Functions:**
      * `segment_encoded_sequence(encoded_seq, seq_length)`: Splits the long stream of tokens into fixed-size chunks (e.g., 256 tokens per chunk).
      * `create_training_sequences(dataset, tokenizer, max_length)`: Generates the `(input, target)` pairs. For a causal language model (like GPT), the "target" is simply the "input" shifted by one position to the right.

## 🚀 How to Run

1.  **Clone the Repository:**
    ```bash
    git clone [https://github.com/your-username/your-repo-name.git](https://github.com/your-username/your-repo-name.git)
    ```
2.  **Open the Notebook:**
    You can run the `.ipynb` file using Jupyter Lab, VS Code, or Google Colab.
3.  **Install Dependencies:**
    Ensure you have the required libraries installed:
    ```bash
    pip install numpy pandas
    ```

## 🧠 What I Learned

  * **Low-Level NLP:** How to process text without relying on high-level libraries like Hugging Face `transformers` for the basic steps.
  * **Probabilistic Modeling:** The difference between *Greedy* and *Random* sampling and how it affects the "creativity" of generated text.
  * **Tensor Shapes:** The importance of precise array shaping (batch size, sequence length) when preparing data for Neural Networks.
  * **Arabic NLP:** Handling non-Latin scripts and the specific challenges of tokenizing rich morphological languages.

## 🔗 Resources

  * [Google Cloud Skills Boost - GSP531](https://www.google.com/search?q=https://www.cloudskillsboost.google/focuses/132630%3Fparent%3Dcatalog)
  * [Google DeepMind Research](https://deepmind.google/research/)

-----

*Disclaimer: This repository is for educational purposes and documents my personal solution to the challenge lab.*

```

