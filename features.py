from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def build_pipeline(
    max_features: int = 30_000,
    ngram_range=(1, 2),
    class_weight='balanced',     # ← Crucial for imbalanced fake/real data!
    random_state=42
):
    """
    Builds an optimized TF-IDF + Logistic Regression pipeline for fake news detection.
    
    Args:
        max_features: Maximum number of features (vocabulary size)
        ngram_range: Tuple for n-grams (e.g., (1,2) = unigrams + bigrams)
        class_weight: 'balanced' auto-weights classes inversely to frequency
        random_state: For reproducibility
    
    Returns:
        sklearn Pipeline ready for training
    """
    tfidf = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        lowercase=True,              # Always lowercase (safe)
        stop_words='english',        # Remove common words (huge boost!)
        strip_accents='unicode',     # Handle accents properly
        min_df=2,                    # Ignore very rare words (reduce noise)
        max_df=0.95,                 # Ignore words in >95% docs (e.g. boilerplate)
        sublinear_tf=True,           # Apply sublinear scaling (1 + log(tf))
        norm='l2'                    # Default, but explicit is good
    )

    clf = LogisticRegression(
        max_iter=1000,
        C=1.0,                       # You can tune this later
        solver='saga',               # Best for large sparse data + supports l1/l2
        class_weight=class_weight,
        random_state=random_state,
        n_jobs=-1                    # Use all CPU cores
    )

    pipe = Pipeline([
        ('tfidf', tfidf),
        ('clf', clf)
    ])

    return pipe