import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import tensorflow as tf
import joblib

plt.switch_backend('Agg')

# Import custom utilities
from utils import load_object

# Configuration
MODELS_DIR = 'models'
MODEL_PATH = os.path.join(MODELS_DIR, 'spam_model.h5')
TEST_DATA_PATH = os.path.join(MODELS_DIR, 'test_data.joblib')
HISTORY_PATH = os.path.join(MODELS_DIR, 'history.joblib')
RESULTS_DIR = 'results'

os.makedirs(RESULTS_DIR, exist_ok=True)

def evaluate_model():
    print("Loading model and test data...")
    current_model_path = MODEL_PATH
    if not os.path.exists(current_model_path):
        # Check if it was saved as a directory (newer Keras)
        path_without_h5 = current_model_path.replace('.h5', '')
        if os.path.isdir(path_without_h5):
            current_model_path = path_without_h5
    
    model = tf.keras.models.load_model(current_model_path)
    test_data = load_object(TEST_DATA_PATH)
    X_test = test_data['X_test']
    y_test = test_data['y_test']
    
    print("Generating predictions...")
    y_pred_prob = model.predict(X_test)
    y_pred = (y_pred_prob > 0.5).astype(int)
    
    # 1. Classification Report
    print("\nClassification Report:")
    report = classification_report(y_test, y_pred, target_names=['Ham', 'Spam'])
    print(report)
    
    with open(os.path.join(RESULTS_DIR, 'classification_report.txt'), 'w') as f:
        f.write(report)
    
    # 2. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Ham', 'Spam'], yticklabels=['Ham', 'Spam'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix - SMS Spam Detection')
    plt.savefig(os.path.join(RESULTS_DIR, 'confusion_matrix.png'))
    plt.close()
    
    # 3. Training History Plot
    history = load_object(HISTORY_PATH)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    ax1.plot(history['accuracy'], label='Train Accuracy')
    ax1.plot(history['val_accuracy'], label='Val Accuracy')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    
    ax2.plot(history['loss'], label='Train Loss')
    ax2.plot(history['val_loss'], label='Val Loss')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    
    plt.savefig(os.path.join(RESULTS_DIR, 'training_history.png'))
    plt.close()
    
    # 4. Detailed Metrics for Spam
    metrics = {
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision (Spam)': precision_score(y_test, y_pred),
        'Recall (Spam)': recall_score(y_test, y_pred),
        'F1-Score (Spam)': f1_score(y_test, y_pred)
    }
    
    print("\nFinal Metrics (Focus on Spam):")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")
        
    # Save metrics to JSON or simple text
    with open(os.path.join(RESULTS_DIR, 'final_metrics.txt'), 'w') as f:
        for k, v in metrics.items():
            f.write(f"{k}: {v:.4f}\n")
            
    print(f"\nEvaluation reports and plots saved to '{RESULTS_DIR}' directory.")

if __name__ == "__main__":
    evaluate_model()
