# src/evaluate.py
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, confusion_matrix, roc_auc_score
)
from src.preprocess import preprocess_text


def evaluate(model_path: str, data_path: str):
    # Load model and data
    pipe = joblib.load(model_path)
    df = pd.read_csv(data_path)

    # Basic cleaning
    df = df.dropna(subset=['text', 'label']).reset_index(drop=True)

    # Create content column
    if 'title' in df.columns:
        df['content'] = (df['title'].fillna('') + ' ' + df['text'].fillna('')).str.strip()
    else:
        df['content'] = df['text'].astype(str)

    # Preprocess text
    print("Preprocessing text...")
    df['content'] = df['content'].apply(preprocess_text)

    # Convert labels safely
    label_map = {'fake': 0, 'real': 1, 'FAKE': 0, 'REAL': 1, 'Fake': 0, 'Real': 1}
    if df['label'].dtype == 'object':
        df['label'] = df['label'].astype(str).str.lower().map(label_map)

    # Critical: Drop rows where label mapping failed (e.g. unknown labels)
    initial_len = len(df)
    df = df.dropna(subset=['label']).reset_index(drop=True)
    df['label'] = df['label'].astype(int)

    if len(df) == 0:
        raise ValueError("No valid samples left after preprocessing and label mapping!")

    if initial_len > len(df):
        print(f"Warning: Dropped {initial_len - len(df)} samples due to invalid/missing labels")

    # Check for binary classification
    unique_labels = np.unique(df['label'])
    if set(unique_labels) != {0, 1}:
        raise ValueError(f"Labels must be binary (0 and 1). Found: {unique_labels}")

    y_true = df['label']
    y_pred = pipe.predict(df['content'])

    # Print metrics
    print("\nEvaluation Results")
    print("-" * 50)
    print(f"Total samples: {len(y_true)}")
    print(f"Accuracy:  {accuracy_score(y_true, y_pred):.4f}")
    print(f"Precision: {precision_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"Recall:    {recall_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"F1-score:  {f1_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"Confusion Matrix:\n{confusion_matrix(y_true, y_pred)}")

    # ROC-AUC (safe handling)
    try:
        if hasattr(pipe, "predict_proba"):
            prob_pos = pipe.predict_proba(df['content'])[:, 1]
            # Check if probabilities are meaningful
            if len(np.unique(prob_pos)) > 1:
                auc = roc_auc_score(y_true, prob_pos)
                print(f"ROC-AUC:   {auc:.4f}")
            else:
                print("ROC-AUC:   unavailable (degenerate probabilities)")
        else:
            print("ROC-AUC:   unavailable (model has no predict_proba)")
    except Exception as e:
        print(f"ROC-AUC:   error - {e}")

    print("-" * 50)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate a trained fake news detection model")
    parser.add_argument('--model', type=str, default='models/pipeline.joblib',
                        help='Path to the trained model (.joblib)')
    parser.add_argument('--data', type=str, default='data/raw/news.csv',
                        help='Path to the test CSV file')
    args = parser.parse_args()

    evaluate(args.model, args.data)