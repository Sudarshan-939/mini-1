import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import numpy as np


class CropRecommendationModel:
    def __init__(self, use_ensemble=True):
        self.model = None
        self.data_processor = None
        self.use_ensemble = use_ensemble

    def initialize_model(self):
        """Initialize model with optimized parameters and ensemble approach"""
        
        # Enhanced XGBoost with better hyperparameters
        xgb_model = xgb.XGBClassifier(
            n_estimators=500,           # Increased from 200
            max_depth=10,               # Increased from 8 for more complexity
            learning_rate=0.05,         # Reduced for better convergence
            subsample=0.9,              # Increased from 0.8
            colsample_bytree=0.9,       # Increased from 0.8
            colsample_bylevel=0.8,      # New parameter for column sampling
            min_child_weight=3,         # Prevent overfitting on small groups
            gamma=0.1,                  # Minimum loss reduction
            reg_alpha=0.3,              # Increased L1 regularization
            reg_lambda=1.0,             # Increased L2 regularization
            random_state=42,
            eval_metric='mlogloss',
            tree_method='hist',         # Faster training
            use_label_encoder=False
        )
        
        if self.use_ensemble:
            # Random Forest with optimized parameters
            rf_model = RandomForestClassifier(
                n_estimators=300,
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                max_features='sqrt',
                random_state=42,
                n_jobs=-1
            )
            
            # Gradient Boosting for additional diversity
            gb_model = GradientBoostingClassifier(
                n_estimators=300,
                max_depth=10,
                learning_rate=0.05,
                subsample=0.9,
                min_samples_split=5,
                random_state=42
            )
            
            # Soft voting ensemble - combines probabilities
            self.model = VotingClassifier(
                estimators=[
                    ('xgb', xgb_model),
                    ('rf', rf_model),
                    ('gb', gb_model)
                ],
                voting='soft',
                weights=[2, 1, 1],  # Give more weight to XGBoost
                n_jobs=-1
            )
        else:
            self.model = xgb_model

    def train(self, X_train, y_train, X_val=None, y_val=None):
        """Train the model"""
        if self.model is None:
            self.initialize_model()

        if self.use_ensemble:
            # VotingClassifier doesn't support eval_set or verbose
            self.model.fit(X_train, y_train)
        else:
            # XGBoost supports eval_set
            eval_set = [(X_train, y_train)]
            if X_val is not None and y_val is not None:
                eval_set.append((X_val, y_val))

            self.model.fit(
                X_train, y_train,
                eval_set=eval_set,
                verbose=False
            )

    def _prepare_input(self, X):
        """Prepare input features - apply engineering if needed"""
        import pandas as pd
        
        # If input has 7 features, apply feature engineering
        if X.shape[1] == 7:
            # Convert to DataFrame with proper column names
            df = pd.DataFrame(X, columns=['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall'])
            
            # Apply feature engineering if the processor has it enabled
            if hasattr(self.data_processor, 'use_feature_engineering') and self.data_processor.use_feature_engineering:
                df_engineered = self.data_processor.engineer_features(df)
                feature_cols = [col for col in df_engineered.columns 
                              if col not in ['label', 'label_encoded'] and 
                              df_engineered[col].dtype in ['float64', 'int64']]
                X = df_engineered[feature_cols].values
            
            # Apply scaling
            X = self.data_processor.scaler.transform(X)
        
        return X

    def predict(self, X):
        """Make predictions with automatic feature engineering"""
        if self.model is None:
            raise ValueError("Model not trained yet")
        X_prepared = self._prepare_input(X)
        return self.model.predict(X_prepared)

    def predict_proba(self, X):
        """Get prediction probabilities with automatic feature engineering"""
        if self.model is None:
            raise ValueError("Model not trained yet")
        X_prepared = self._prepare_input(X)
        return self.model.predict_proba(X_prepared)

    def evaluate(self, X_test, y_test):
        """Evaluate model performance"""
        y_pred = self.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)

        print(f"Model Accuracy: {accuracy:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))

        return accuracy, y_pred

    def get_feature_importance(self):
        """Get feature importance (handles both single and ensemble models)"""
        if self.model is None:
            return None

        if self.use_ensemble:
            # For ensemble, average importance across models
            importance_dict = {}
            
            # XGBoost importance
            xgb_model = self.model.named_estimators_['xgb']
            xgb_importance = xgb_model.feature_importances_
            
            # Random Forest importance
            rf_model = self.model.named_estimators_['rf']
            rf_importance = rf_model.feature_importances_
            
            # Gradient Boosting importance
            gb_model = self.model.named_estimators_['gb']
            gb_importance = gb_model.feature_importances_
            
            # Average the importances (weighted by model weights)
            weights = np.array([2, 1, 1])  # Same as voting weights
            weights = weights / weights.sum()
            
            avg_importance = (xgb_importance * weights[0] + 
                            rf_importance * weights[1] + 
                            gb_importance * weights[2])
            
            return dict(zip(self.data_processor.get_feature_names(), avg_importance))
        else:
            # Single model
            importance = self.model.feature_importances_
            return dict(zip(self.data_processor.get_feature_names(), importance))

    def save_model(self, file_path):
        """Save the trained model"""
        if self.model is None:
            raise ValueError("No model to save")

        model_data = {
            'model': self.model,
            'data_processor': self.data_processor
        }
        joblib.dump(model_data, file_path)

    def load_model(self, file_path):
        """Load a trained model"""
        model_data = joblib.load(file_path)
        self.model = model_data['model']
        self.data_processor = model_data['data_processor']