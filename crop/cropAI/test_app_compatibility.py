"""
Quick test to ensure the app can use the enhanced model correctly
"""
import numpy as np
from models import CropRecommendationModel
from config import Config

# Load model
print("Loading enhanced model...")
model = CropRecommendationModel()
model.load_model(Config.MODEL_PATH)

# Test prediction with basic 7 features
test_input = np.array([[90, 42, 43, 20.87, 82.0, 6.5, 202.9]])  # Example values

print("\nTest Input (7 features):")
print(test_input)

# The model's data_processor should handle feature engineering internally
# But we need to check if this works correctly...

print("\nAttempting prediction...")
try:
    prediction = model.predict(test_input)
    proba = model.predict_proba(test_input)
    crop_name = model.data_processor.label_encoder.inverse_transform(prediction)[0]
    
    print(f"✓ Prediction successful!")
    print(f"  Predicted crop: {crop_name}")
    print(f"  Confidence: {proba[0][prediction[0]] * 100:.2f}%")
except Exception as e:
    print(f"✗ Error during prediction: {e}")
    print("\nThis means the model expects engineered features but app provides only 7 features.")
    print("We need to update the prediction pipeline...")
