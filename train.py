# src/train.py
import argparse
import joblib
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from src.preprocess import preprocess_text
from src.features import build_pipeline  # assuming you renamed it


def load_data(path: str) -> pd.DataFrame:
    if not Path(path).exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    
    df = pd.read_csv(path)
    required = ['text']
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if 'label' not in df.columns:
        raise ValueError("Dataset must have a 'label' column")

    initial_len = len(df)
    df = df.dropna(subset=['text', 'label']).reset_index(drop=True)
    print(f"Loaded {len(df)} samples (dropped {initial_len - len(df)} with missing values)")
    return df


def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    print("Preparing data...")

    # Combine title + text
    if 'title' in df.columns:
        df['content'] = (df['title'].fillna('') + " " + df['text'].fillna('')).str.strip()
        print("Using title + text as content")
    else:
        df['content'] = df['text'].astype(str)
        print("Using only text as content")

    print("Preprocessing text (this may take a while)...")
    df['content'] = df['content'].apply(preprocess_text)

    # === Safe label mapping ===
    original_labels = df['label'].copy()

    if df['label'].dtype == 'object':
        labels_str = df['label'].astype(str).str.lower()
        
        # Try common fake/real labels
        if set(labels_str.unique()).issuperset({'fake', 'real'}):
            mapping = {'fake': 0, 'real': 1}
            print("Detected fake/real labels → mapping to 0/1")
        elif set(labels_str.unique()).issuperset({'0', '1'}):
            mapping = {'0': 0, '1': 1}
            print("Detected 0/1 string labels")
        else:
            unique = sorted(labels_str.unique())
            mapping = {label: idx for idx, label in enumerate(unique)}
            print(f"Generic labels detected: {unique} → mapped to 0-{len(unique)-1}")

        df['label'] = labels_str.map(mapping)
    else:
        df['label'] = pd.to_numeric(df['label'], errors='raise')
        df['label'] = df['label'].astype(int)

    # Final validation
    invalid = df['label'].isna().sum()
    if invalid > 0:
        df = df.dropna(subset=['label']).reset_index(drop=True)
        print(f"Warning: Dropped {invalid} rows with unmappable labels")

    unique_labels = sorted(df['label'].unique())
    if set(unique_labels) != {0, 1}:
        print(f"Warning: Found labels {unique_labels}. This is NOT binary classification!")
        print("Forcing binary: treating 0 as fake, all others as real")
        df['label'] = df['label'].apply(lambda x: 0 if x == 0 else 1)
        unique_labels = [0, 1]

    print(f"Final classes: {unique_labels} | Distribution: {df['label'].value_counts().to_dict()}")
    return df


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train Fake News Detector")
    parser.add_argument('--data', type=str, default='data/raw/news.csv',
                        help='Path to training CSV')
    parser.add_argument('--out', type=str, default='models/pipeline.joblib',
                        help='Where to save the trained model')
    parser.add_argument('--test-size', type=float, default=0.2)
    parser.add_argument('--random-state', type=int, default=42)
    args = parser.parse_args()

    # Create models directory
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    # Load and prepare
    df = load_data(args.data)
    df = prepare_data(df)

    X = df['content']
    y = df['label']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y
    )

    print(f"\nTraining on {len(X_train)} samples, testing on {len(X_test)}")

    # Build and train pipeline
    pipe = build_pipeline(
        max_features=50_000,
        ngram_range=(1, 3),
        class_weight='balanced',
        random_state=args.random_state
    )
    print("Training model...")
    pipe.fit(X_train, y_train)

    # Evaluate
    preds = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)[:, 1] if hasattr(pipe, 'predict_proba') else None

    print("\n" + "="*60)
    print("FINAL TEST RESULTS")
    print("="*60)
    print(classification_report(y_test, preds, digits=4))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, preds))
    if proba is not None:
        from sklearn.metrics import roc_auc_score
        print(f"ROC-AUC: {roc_auc_score(y_test, proba):.4f}")
    print("="*60)

    # Save
    joblib.dump(pipe, args.out)
    print(f"\nModel saved to: {args.out}")
    print(f"Model size: {Path(args.out).stat().st_size / 1e6:.1f} MB")