import joblib
from config import Config
from utils.data_processor import DataProcessor
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load model
model_data = joblib.load(Config.MODEL_PATH)
model = model_data['model']

# Load and prepare data
data_processor = DataProcessor(use_feature_engineering=True)
df = data_processor.load_data(Config.DATA_PATH)
X = data_processor.prepare_features(df, fit_scaler=True)
y = df['label_encoded']

# Split data (same seed as training)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\nFinal Model Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"Features Used: {X.shape[1]} (7 original + {X.shape[1]-7} engineered)")
print(f"Test Samples: {len(X_test)}")
