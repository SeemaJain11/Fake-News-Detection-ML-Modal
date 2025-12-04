# src/preprocess.py
import re
from typing import Set
import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from nltk.tag import pos_tag

# Download once (safe for production)
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('averaged_perceptron_tagger', quiet=True)  # Needed for POS

# Cache stopwords once
STOPWORDS: Set[str] = set(stopwords.words('english'))

# Optional: remove negative contractions from stopwords (very helpful!)
STOPWORDS.difference_update({'no', 'not', 'nor', 'neither', 'never'})

# Initialize lemmatizer
LEMMATIZER = WordNetLemmatizer()


def get_wordnet_pos(treebank_tag: str) -> str:
    """Map POS tag to WordNet format for better lemmatization."""
    if treebank_tag.startswith('J'):
        return wordnet.ADJ
    elif treebank_tag.startswith('V'):
        return wordnet.VERB
    elif treebank_tag.startswith('N'):
        return wordnet.NOUN
    elif treebank_tag.startswith('R'):
        return wordnet.ADV
    else:
        return wordnet.NOUN  # default


def clean_text(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        return ""

    text = text.lower()

    # Replace URLs
    text = re.sub(r'https?://\S+|www\.\S+', ' url ', text)

    # Replace emails
    text = re.sub(r'\S+@\S+', ' email ', text)

    # Replace numbers (optional: keep if useful)
    text = re.sub(r'\d+', ' num ', text)

    # Fix contractions (don't → do not)
    contractions = {
        "n't": " not", "'s": " is", "'re": " are", "'ve": " have",
        "'ll": " will", "'d": " would", "'m": " am"
    }
    for cont, exp in contractions.items():
        text = text.replace(cont, exp)

    # Remove HTML tags
    text = re.sub(r'<.*?>', ' ', text)

    # Replace multiple punctuation (e.g., !!! → !)
    text = re.sub(r'[!?.]{2,}', lambda m: m.group(0)[0], text)

    # Replace multiple spaces
    text = re.sub(r'\s+', ' ', text).strip()

    return text


def preprocess_text(
    text: str,
    remove_stopwords: bool = True,
    lemmatize: bool = True,
    keep_punctuation: bool = False
) -> str:
    """
    Full preprocessing pipeline optimized for fake news detection.
    
    Args:
        text: Raw input string
        remove_stopwords: Remove common English stopwords
        lemmatize: Apply POS-aware lemmatization (highly recommended)
        keep_punctuation: If True, keep ! ? . (often useful for fake news!)
    
    Returns:
        Clean, preprocessed text ready for TF-IDF
    """
    text = clean_text(text)

    # Tokenize
    tokens = word_tokenize(text)

    if not keep_punctuation:
        # Keep only alphanumeric tokens
        tokens = [t for t in tokens if t.isalpha() or t in {'num', 'url', 'email'}]

    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]

    if lemmatize:
        # POS tagging + lemmatization (big accuracy boost!)
        tagged = pos_tag(tokens)
        tokens = [
            LEMMATIZER.lemmatize(word, get_wordnet_pos(tag))
            for word, tag in tagged
        ]

    return ' '.join(tokens)


# Fast version for prediction (skip POS tagging if speed is critical)
def preprocess_text_fast(text: str) -> str:
    """Faster version without POS tagging (good for real-time inference)"""
    text = clean_text(text)
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t.isalpha() and t not in STOPWORDS]
    tokens = [LEMMATIZER.lemmatize(t) for t in tokens]  # noun default
    return ' '.join(tokens)