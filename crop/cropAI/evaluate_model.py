"""
Evaluation script to test the enhanced CropAI model
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from models import CropRecommendationModel
from utils.data_processor import DataProcessor
from config import Config
import joblib
import os


def evaluate_model():
    """Comprehensive model evaluation"""
    print("=" * 80)
    print("CROPAI MODEL EVALUATION - ENHANCED VERSION")
    print("=" * 80)
    
    # Load data
    print("\n[*] Loading dataset...")
    data_processor = DataProcessor(use_feature_engineering=True)
    df = data_processor.load_data(Config.DATA_PATH)
    
    print(f"   Total samples: {len(df)}")
    print(f"   Crop types: {len(df['label'].unique())}")
    
    # Prepare features
    X = data_processor.prepare_features(df, fit_scaler=True)
    y = df['label_encoded']
    
    print(f"   Total features (with engineering): {X.shape[1]}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print("\n" + "=" * 80)
    print("[+] LOADING TRAINED MODEL")
    print("=" * 80)
    
    # Load the trained model
    model_data = joblib.load(Config.MODEL_PATH)
    model = model_data['model']
    data_processor_saved = model_data['data_processor']
    
    print("   [OK] Model loaded successfully!")
    
    # Make predictions
    print("\n" + "=" * 80)
    print("[*] MODEL PERFORMANCE")
    print("=" * 80)
    
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\n   >>> Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Detailed classification report
    print("\n" + "=" * 80)
    print("[*] DETAILED CLASSIFICATION REPORT")
    print("=" * 80)
    
    crop_names = data_processor_saved.get_crop_names()
    report = classification_report(y_test, y_pred, target_names=crop_names)
    print(report)
    
    # Confusion matrix
    print("\n" + "=" * 80)
    print("[*] CREATING CONFUSION MATRIX")
    print("=" * 80)
    
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(14, 12))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=crop_names, yticklabels=crop_names)
    plt.title(f'Confusion Matrix - Accuracy: {accuracy:.4f}', fontsize=16, fontweight='bold')
    plt.xlabel('Predicted', fontsize=12)
    plt.ylabel('Actual', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    os.makedirs('static/plots', exist_ok=True)
    plt.savefig('static/plots/confusion_matrix_enhanced.png', dpi=150)
    print("   [OK] Confusion matrix saved to: static/plots/confusion_matrix_enhanced.png")
    plt.close()
    
    # Per-crop accuracy
    print("\n" + "=" * 80)
    print("[*] PER-CROP ACCURACY")
    print("=" * 80)
    
    per_crop_accuracy = []
    for i, crop in enumerate(crop_names):
        mask = y_test == i
        if mask.sum() > 0:
            crop_acc = accuracy_score(y_test[mask], y_pred[mask])
            per_crop_accuracy.append((crop, crop_acc, mask.sum()))
    
    per_crop_accuracy.sort(key=lambda x: x[1], reverse=True)
    
    print(f"\n{'Rank':<6} {'Crop':<20} {'Accuracy':<12} {'Samples':<10}")
    print("-" * 50)
    for rank, (crop, acc, samples) in enumerate(per_crop_accuracy, 1):
        print(f"{rank:<6} {crop:<20} {acc:.4f} ({acc*100:.1f}%)  {samples:<10}")
    
    # Model type info
    print("\n" + "=" * 80)
    print("[*] MODEL CONFIGURATION")
    print("=" * 80)
    print(f"   Model Type: Ensemble (XGBoost + Random Forest + Gradient Boosting)")
    print(f"   Feature Engineering: Enabled")
    print(f"   Total Features: {X.shape[1]}")
    print(f"   Original Features: 7")
    print(f"   Engineered Features: {X.shape[1] - 7}")
    
    # Summary
    print("\n" + "=" * 80)
    print("[SUCCESS] EVALUATION COMPLETED!")
    print("=" * 80)
    print(f"\n   Final Metrics:")
    print(f"   - Overall Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"   - Best Performing Crop: {per_crop_accuracy[0][0]} ({per_crop_accuracy[0][1]*100:.1f}%)")
    print(f"   - Avg. Per-Crop Accuracy: {np.mean([acc for _, acc, _ in per_crop_accuracy]):.4f}")
    print("\n" + "=" * 80)


if __name__ == "__main__":
    evaluate_model()
