"""
Syntecxhub Internship - Project 2: Spam Detection
-------------------------------------------------
Steps:
  1. Load labeled spam/ham dataset and preprocess text (clean, tokenize)
  2. Convert text to vectors using TF-IDF (or CountVectorizer)
  3. Train Naive Bayes and Logistic Regression, evaluate with precision/recall/F1
  4. Save the best pipeline (vectorizer + model) to reuse for predictions

Run:
    python spam_detection.py
    python spam_detection.py --data data/spam.csv
"""

import argparse
import os
import re

import joblib
import matplotlib

matplotlib.use("Agg")  # save plots without needing a display
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

RANDOM_STATE = 42


# ----------------------------------------------------------------------------
# 1. Load + preprocess
# ----------------------------------------------------------------------------
def load_data(path):
    """Load the SMS Spam Collection (spam.csv: columns v1=label, v2=text)."""
    try:
        df = pd.read_csv(path, encoding="latin-1")
    except FileNotFoundError:
        raise SystemExit(
            f"Dataset not found at '{path}'.\n"
            "Download 'SMS Spam Collection' (spam.csv) from Kaggle/UCI and put it "
            "in the data/ folder."
        )
    # Support both the Kaggle format (v1, v2) and a clean (label, text) format
    if {"v1", "v2"}.issubset(df.columns):
        df = df[["v1", "v2"]].rename(columns={"v1": "label", "v2": "text"})
    elif {"label", "text"}.issubset(df.columns):
        df = df[["label", "text"]]
    else:
        raise SystemExit("CSV must have columns (v1, v2) or (label, text).")
    df = df.dropna().drop_duplicates().reset_index(drop=True)
    df["label_num"] = df["label"].str.lower().map({"ham": 0, "spam": 1})
    return df


def clean_text(text):
    """Lowercase, replace urls/numbers, remove punctuation, normalise spaces."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " url ", text)
    text = re.sub(r"\d+", " num ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# ----------------------------------------------------------------------------
# 2-3. Build pipelines, train, evaluate
# ----------------------------------------------------------------------------
def build_pipelines():
    return {
        "Naive Bayes": Pipeline([
            ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2)),
            ("model", MultinomialNB(alpha=0.1)),
        ]),
        "Logistic Regression": Pipeline([
            ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2)),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]),
    }


def save_confusion_matrix(y_true, y_pred, name, out_dir):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Purples",
                xticklabels=["Ham", "Spam"], yticklabels=["Ham", "Spam"])
    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    path = os.path.join(out_dir, f"confusion_matrix_{name.lower().replace(' ', '_')}.png")
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def main(data_path):
    os.makedirs("images", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    # Load + EDA
    df = load_data(data_path)
    print(f"Dataset size: {len(df)} messages")
    print(df["label"].value_counts(), "\n")

    plt.figure(figsize=(4, 4))
    sns.countplot(x="label", data=df, palette=["#7c5cff", "#e5484d"])
    plt.title("Spam vs Ham Count")
    plt.tight_layout()
    plt.savefig("images/class_distribution.png", dpi=150)
    plt.close()

    # Preprocess
    df["clean_text"] = df["text"].apply(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], df["label_num"],
        test_size=0.2, random_state=RANDOM_STATE, stratify=df["label_num"],
    )

    # Train + evaluate every model
    results, fitted = [], {}
    for name, pipe in build_pipelines().items():
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        fitted[name] = pipe
        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, preds),
            "Precision": precision_score(y_test, preds),
            "Recall": recall_score(y_test, preds),
            "F1": f1_score(y_test, preds),
        })
        print(f"===== {name} =====")
        print(classification_report(y_test, preds, target_names=["Ham", "Spam"]))
        save_confusion_matrix(y_test, preds, name, "images")

    res = pd.DataFrame(results).round(4)
    print("\nModel comparison:\n", res.to_string(index=False))
    res.to_csv("results.csv", index=False)

    # Comparison bar chart
    res.set_index("Model")[["Accuracy", "Precision", "Recall", "F1"]].plot(
        kind="bar", figsize=(8, 5), colormap="Purples_r")
    plt.title("Model Comparison")
    plt.ylim(0.8, 1.01)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig("images/model_comparison.png", dpi=150)
    plt.close()

    # Save best pipeline (by F1) - vectorizer + model in one file
    best_name = res.sort_values("F1", ascending=False).iloc[0]["Model"]
    joblib.dump(fitted[best_name], "models/spam_pipeline.joblib")
    print(f"\nBest model: {best_name}  -> saved to models/spam_pipeline.joblib")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/spam.csv", help="path to spam.csv")
    main(parser.parse_args().data)
