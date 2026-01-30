import os
import sys
import tensorflow as tf
import numpy as np

# Import custom utilities
from utils import clean_text, load_object

# Configuration
MODELS_DIR = 'models'
MODEL_PATH = os.path.join(MODELS_DIR, 'spam_model.h5')
VECTORIZER_PATH = os.path.join(MODELS_DIR, 'tfidf_vectorizer.joblib')

def predict_spam(messages):
    """
    Predicts whether given SMS messages are spam or ham.
    """
    if not os.path.exists(MODEL_PATH):
        # Check if saved as directory
        if os.path.isdir(MODEL_PATH.replace('.h5', '')):
            model_path = MODEL_PATH.replace('.h5', '')
        else:
            print(f"Error: Model not found at {MODEL_PATH}")
            return
    else:
        model_path = MODEL_PATH
        
    print("Loading model and vectorizer...")
    model = tf.keras.models.load_model(model_path)
    tfidf = load_object(VECTORIZER_PATH)
    
    # Preprocess messages
    cleaned_messages = [clean_text(m) for m in messages]
    
    # Vectorize
    X = tfidf.transform(cleaned_messages).toarray()
    
    # Predict
    probabilities = model.predict(X)
    predictions = (probabilities > 0.5).astype(int)
    
    print("\nPrediction Results:")
    print("-" * 50)
    for i, msg in enumerate(messages):
        label = "SPAM" if predictions[i][0] == 1 else "HAM"
        prob = probabilities[i][0] if predictions[i][0] == 1 else 1 - probabilities[i][0]
        print(f"Message: {msg}")
        print(f"Result:  {label} (Confidence: {prob:.2%})")
        print("-" * 50)

if __name__ == "__main__":
    if len(sys.argv) > 1:
        # Predict messages from command line arguments
        predict_spam(sys.argv[1:])
    else:
        # Interactive mode
        print("SMS Spam Detection - Inference Tool")
        while True:
            msg = input("\nEnter an SMS message (or 'exit' to quit): ")
            if msg.lower() == 'exit':
                break
            predict_spam([msg])
