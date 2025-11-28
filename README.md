# labs
# Google DeepMind: Train a Small Language Model (Challenge Lab)

**Lab ID:** GSP531  
**Platform:** Google Cloud Skills Boost  
**Author:** [Your Name/Username]  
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
