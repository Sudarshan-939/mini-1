import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import seaborn as sns
from models import CropRecommendationModel
from utils.data_processor import DataProcessor
from config import Config
import joblib
import os


def create_visualizations(df, data_processor):
    """Create data visualization plots"""
    os.makedirs('static/plots', exist_ok=True)

    # Crop distribution
    plt.figure(figsize=(12, 8))
    df['label'].value_counts().plot(kind='bar')
    plt.title('Crop Distribution in Dataset')
    plt.xlabel('Crop Type')
    plt.ylabel('Count')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('static/plots/crop_distribution.png')
    plt.close()

    # Feature correlations
    plt.figure(figsize=(10, 8))
    numeric_cols = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
    correlation_matrix = df[numeric_cols].corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
    plt.title('Feature Correlation Matrix')
    plt.tight_layout()
    plt.savefig('static/plots/correlation_matrix.png')
    plt.close()


def train_crop_model():
    """Main training function with cross-validation and ensemble"""
    print("=" * 70)
    print("CROP RECOMMENDATION MODEL TRAINING - ENHANCED VERSION")
    print("=" * 70)
    print("\nLoading and preprocessing data...")

    # Initialize data processor with feature engineering enabled
    data_processor = DataProcessor(use_feature_engineering=True)

    # Load data
    df = data_processor.load_data(Config.DATA_PATH)

    print(f"\nDataset Statistics:")
    print(f"  - Total samples: {len(df)}")
    print(f"  - Crop types: {len(df['label'].unique())}")
    print(f"  - Features after engineering: Will be calculated...")

    # Create visualizations
    create_visualizations(df, data_processor)

    # Prepare features and target
    X = data_processor.prepare_features(df, fit_scaler=True)
    y = df['label_encoded']
    
    print(f"  - Total features: {X.shape[1]}")
    print(f"    (Original: 7, Engineered: {X.shape[1] - 7})")

    # Check class balance
    class_counts = df['label'].value_counts()
    print(f"\nClass Balance Analysis:")
    print(f"  - Min samples: {class_counts.min()}")
    print(f"  - Max samples: {class_counts.max()}")
    print(f"  - Balance ratio: {class_counts.min() / class_counts.max():.2f}")

    # Apply SMOTE if there's significant class imbalance
    use_smote = (class_counts.min() / class_counts.max()) < 0.5
    if use_smote:
        print("\n⚠️  Detected class imbalance. Applying SMOTE...")
        smote = SMOTE(random_state=42, k_neighbors=3)
        X, y = smote.fit_resample(X, y)
        print(f"  - Resampled to {len(X)} samples")

    # Split data with stratification
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nData Split:")
    print(f"  - Training samples: {len(X_train)}")
    print(f"  - Testing samples: {len(X_test)}")

    # Cross-validation setup
    print("\n" + "=" * 70)
    print("CROSS-VALIDATION EVALUATION (5-Fold)")
    print("=" * 70)
    
    # Create model for cross-validation
    cv_model = CropRecommendationModel(use_ensemble=True)
    cv_model.data_processor = data_processor
    cv_model.initialize_model()
    
    # Perform stratified k-fold cross-validation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(cv_model.model, X_train, y_train, 
                                cv=skf, scoring='accuracy', n_jobs=-1)
    
    print(f"\nCross-Validation Results:")
    print(f"  - Fold Scores: {[f'{score:.4f}' for score in cv_scores]}")
    print(f"  - Mean Accuracy: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")

    # Train final model on full training set
    print("\n" + "=" * 70)
    print("TRAINING FINAL ENSEMBLE MODEL")
    print("=" * 70)
    print("\nModel Configuration:")
    print("  - Using ensemble of XGBoost, Random Forest, and Gradient Boosting")
    print("  - Feature engineering: ENABLED")
    print("  - Advanced hyperparameters: OPTIMIZED")
    
    crop_model = CropRecommendationModel(use_ensemble=True)
    crop_model.data_processor = data_processor
    crop_model.initialize_model()
    
    print("\nTraining in progress...")
    crop_model.train(X_train, y_train, X_test, y_test)

    # Evaluate model
    print("\n" + "=" * 70)
    print("MODEL EVALUATION")
    print("=" * 70)
    accuracy, y_pred = crop_model.evaluate(X_test, y_test)

    # Feature importance
    print("\n" + "=" * 70)
    print("TOP 15 FEATURE IMPORTANCE")
    print("=" * 70)
    feature_importance = crop_model.get_feature_importance()
    if feature_importance:
        sorted_features = sorted(feature_importance.items(), 
                               key=lambda x: x[1], reverse=True)
        for i, (feature, importance) in enumerate(sorted_features[:15], 1):
            print(f"  {i:2d}. {feature:25s}: {importance:.6f}")

    # Save model
    os.makedirs('models', exist_ok=True)
    crop_model.save_model(Config.MODEL_PATH)
    data_processor.save_preprocessor('models/data_preprocessor.pkl')

    # Final summary
    print("\n" + "=" * 70)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 70)
    print(f"\n📊 Performance Metrics:")
    print(f"  - Cross-Validation Accuracy: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
    print(f"  - Test Set Accuracy: {accuracy:.4f}")
    print(f"\n💾 Saved Artifacts:")
    print(f"  - Model: {Config.MODEL_PATH}")
    print(f"  - Preprocessor: models/data_preprocessor.pkl")
    print(f"  - Visualizations: static/plots/")
    print("\n" + "=" * 70)


if __name__ == "__main__":
    train_crop_model()