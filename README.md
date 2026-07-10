# Fake News Classification with NLP

## 1. About the Project

This project explores different Natural Language Processing approaches for classifying news articles as **fake (0)** or **real (1)**. The work starts with traditional text representations such as Bag of Words and TF-IDF, then moves to pretrained word embeddings and transfer learning with DistilBERT.

The main goal is not only to achieve high accuracy, but also to compare how different feature extraction methods and classifiers affect performance.

## 2. Problem Statement

- **Input:** News title and article text
- **Output:** `0` for fake news or `1` for real news
- **Goal:** Train and compare several NLP classification models, select the strongest approach, and use it for prediction and deployment
- **Evaluation focus:** Test accuracy and comparison across different text representations and classifiers

## 3. Dataset and Data Preparation

The dataset contains the following columns:

- `label` – target variable: `0` fake, `1` real
- `title` – news headline
- `text` – full article text
- `subject` – article category
- `date` – publication date

During EDA, several strong source-specific patterns were found. In particular, `subject` was directly associated with the label, and the word `Reuters` was strongly correlated with real-news samples. To reduce data leakage and make the task more meaningful, the following steps were applied:

- removed the `subject` feature from model input
- removed Reuters markers, URLs, usernames, and HTML content
- combined `title` and `text` into one `content` field
- removed exact duplicate title-text pairs
- used a stratified 80/20 train-test split

After cleaning, the dataset contained **36,429 samples**, split into **29,143 training samples** and **7,286 test samples**.

## 4. Feature Extraction and Models

Seven main models were compared:

| Model | Feature Extraction | Classifier | Test Accuracy |
|---|---|---|---:|
| Model 1 | Bag of Words | Logistic Regression | 98.59% |
| Model 2 | Bag of Words | Multinomial Naive Bayes | 94.65% |
| Model 3 | TF-IDF | Logistic Regression | 98.05% |
| Model 4 | TF-IDF + N-grams | Logistic Regression | 98.02% |
| Model 5 | TF-IDF + N-grams | Linear SVM | 99.15% |
| Model 6 | GloVe average embeddings | Logistic Regression | 95.14% |
| Model 7 | DistilBERT transfer learning | DistilBERT classifier | **99.97%** |

## 5. Key Findings

- **Linear SVM with TF-IDF + N-grams** was the strongest traditional machine-learning approach, reaching **99.15% test accuracy**.
- Adding N-grams did not significantly improve Logistic Regression, showing that more features do not always lead to better performance.
- GloVe embeddings produced a compact semantic representation, but averaging word vectors lost word order and some article-specific information.
- Fine-tuned **DistilBERT** achieved the best result at **99.97% test accuracy**.

The very high DistilBERT score should still be interpreted carefully. The dataset contains strong source and writing-style patterns, so evaluation on external or time-separated news data would be useful to confirm real-world generalization.

## 6. Saved Models and Reproducibility

To avoid retraining and support later deployment, the project saves:

- BoW, TF-IDF, and N-gram vectorizers
- Logistic Regression, Naive Bayes, Linear SVM, and GloVe-based classifiers
- GloVe configuration metadata
- fine-tuned DistilBERT model and tokenizer
- label mapping and evaluation results

The DistilBERT model can therefore be loaded directly for evaluation, prediction, or deployment without repeating fine-tuning.

## 7. Project Structure

```text
project-nlp-challenge/
├── dataset/                     # Training and validation data
├── saved_models/                # Saved traditional and DistilBERT models
├── distilbert_results/          # Hugging Face training checkpoints
├── nlp_news_classification.ipynb
├── 02_prediction.ipynb          # Validation prediction workflow
├── text_preprocessing.py        # Text cleaning functions
├── feature_extraction.py        # GloVe embedding helper
├── model_results.csv            # Model comparison results
├── requirements.txt
├── .gitignore
└── README.md
```

## 8. Tech Stack

- Python
- pandas / NumPy
- NLTK
- scikit-learn
- Gensim / GloVe
- Hugging Face Transformers
- PyTorch
- Google Colab

## 9. Setup

```bash
pip install -r requirements.txt
```

For DistilBERT fine-tuning, the project was run in Google Colab with GPU acceleration.

## 10. Next Steps

- deploy the final classifier with a simple web interface
- test the model on external news data to better evaluate generalization
- compare performance on the additional alternative validation datasets

## 11. Author

- Shan Wang – https://github.com/shaniewill
