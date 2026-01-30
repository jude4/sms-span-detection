import re
import string
import joblib
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import os

# Ensure NLTK resources are available
def download_nltk_resources():
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)
    nltk.download('punkt_tab', quiet=True)

download_nltk_resources()

STOP_WORDS = set(stopwords.words('english'))
LEMMATIZER = WordNetLemmatizer()

def clean_text(text):
    """
    Performs comprehensive text cleaning:
    - Lowercasing
    - Removing punctuation and special characters
    - Tokenization
    - Stopword removal
    - Lemmatization
    """
    # Lowercase
    text = text.lower()
    
    # Remove punctuation and special characters
    text = re.sub(f'[{re.escape(string.punctuation)}]', '', text)
    
    # Tokenization
    tokens = word_tokenize(text)
    
    # Remove stopwords and lemmatize
    cleaned_tokens = [LEMMATIZER.lemmatize(w) for w in tokens if w not in STOP_WORDS]
    
    return ' '.join(cleaned_tokens)

def save_object(obj, filepath):
    """Saves a python object (like a vectorizer) to a file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(obj, filepath)
    print(f"Object saved to {filepath}")

def load_object(filepath):
    """Loads a python object from a file."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
    return joblib.load(filepath)
