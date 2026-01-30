import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import joblib

# Import custom utilities
from utils import clean_text, save_object

# Configuration
DATA_PATH = 'sms_data/SMSSpamCollection'
MODELS_DIR = 'models'
VECTORIZER_PATH = os.path.join(MODELS_DIR, 'tfidf_vectorizer.joblib')
MODEL_PATH = os.path.join(MODELS_DIR, 'spam_model.h5')
TRAIN_DATA_PATH = os.path.join(MODELS_DIR, 'train_data.joblib') # For evaluation consistency

os.makedirs(MODELS_DIR, exist_ok=True)

def train_pipeline():
    print("Loading data...")
    df = pd.read_csv(DATA_PATH, sep='\t', names=['label', 'message'])
    
    print("Preprocessing text (with lemmatization)...")
    df['cleaned_message'] = df['message'].apply(clean_text)
    
    X_raw = df['cleaned_message'].values
    y = df['label'].map({'ham': 0, 'spam': 1}).values
    
    # 70% Train, 30% Temp (which will be split into 15/15)
    print("Splitting data...")
    X_train_raw, X_temp_raw, y_train, y_temp = train_test_split(
        X_raw, y, test_size=0.3, random_state=42, stratify=y
    )
    X_val_raw, X_test_raw, y_val, y_test = train_test_split(
        X_temp_raw, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    
    print(f"Train size: {len(X_train_raw)}, Val size: {len(X_val_raw)}, Test size: {len(X_test_raw)}")
    
    print("Fitting TF-IDF Vectorizer...")
    tfidf = TfidfVectorizer(max_features=3000)
    X_train = tfidf.fit_transform(X_train_raw).toarray()
    X_val = tfidf.transform(X_val_raw).toarray()
    X_test = tfidf.transform(X_test_raw).toarray() # We transform test here just to save it easily
    
    # Save vectorizer
    save_object(tfidf, VECTORIZER_PATH)
    
    # Save test data for evaluation script
    test_data = {
        'X_test': X_test,
        'y_test': y_test
    }
    save_object(test_data, os.path.join(MODELS_DIR, 'test_data.joblib'))
    
    print("Building FNN model...")
    model = Sequential([
        Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dropout(0.2),
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    
    print("Starting training...")
    early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
    checkpoint = ModelCheckpoint(MODEL_PATH, monitor='val_loss', save_best_only=True, verbose=1)
    
    history = model.fit(
        X_train, y_train,
        epochs=20,
        batch_size=32,
        validation_data=(X_val, y_val),
        callbacks=[early_stop, checkpoint],
        verbose=1
    )
    
    # Save final history for visualization
    save_object(history.history, os.path.join(MODELS_DIR, 'history.joblib'))
    print("Training finished successfully.")

if __name__ == "__main__":
    train_pipeline()
