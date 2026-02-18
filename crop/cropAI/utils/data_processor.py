import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler, PolynomialFeatures
from sklearn.model_selection import train_test_split
import joblib


class DataProcessor:
    def __init__(self, use_feature_engineering=True):
        self.label_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        self.poly_features = None
        self.use_feature_engineering = use_feature_engineering
        self.feature_columns = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']

    def load_data(self, file_path):
        """Load and preprocess the dataset"""
        df = pd.read_csv(file_path)

        # Basic data validation
        df = self._validate_data(df)

        # Encode target variable
        df['label_encoded'] = self.label_encoder.fit_transform(df['label'])

        return df

    def _validate_data(self, df):
        """Validate and clean the dataset"""
        # Check for missing values
        if df.isnull().sum().any():
            print("Warning: Missing values found. Filling with median...")
            df = df.fillna(df.median(numeric_only=True))

        # Check for duplicates
        if df.duplicated().sum() > 0:
            print(f"Removing {df.duplicated().sum()} duplicate rows...")
            df = df.drop_duplicates()

        return df
    
    def engineer_features(self, df):
        """Create advanced features for better model performance"""
        df_engineered = df.copy()
        
        # NPK Ratios - Important for soil nutrient balance
        df_engineered['NPK_sum'] = df['N'] + df['P'] + df['K']
        df_engineered['NP_ratio'] = df['N'] / (df['P'] + 1)  # +1 to avoid division by zero
        df_engineered['NK_ratio'] = df['N'] / (df['K'] + 1)
        df_engineered['PK_ratio'] = df['P'] / (df['K'] + 1)
        
        # Environmental interactions
        df_engineered['temp_humidity'] = df['temperature'] * df['humidity']
        df_engineered['temp_rainfall'] = df['temperature'] * df['rainfall']
        
        # Nutrient-Environment interactions
        df_engineered['N_temp'] = df['N'] * df['temperature']
        df_engineered['P_humidity'] = df['P'] * df['humidity']
        df_engineered['K_ph'] = df['K'] * df['ph']
        
        # pH categorization effects
        df_engineered['ph_squared'] = df['ph'] ** 2
        df_engineered['ph_deviation'] = np.abs(df['ph'] - 7.0)  # Distance from neutral pH
        
        # Climate indices
        df_engineered['moisture_index'] = df['humidity'] * df['rainfall']
        df_engineered['growing_potential'] = df['temperature'] * df['humidity'] * df['rainfall'] / 1000
        
        return df_engineered

    def prepare_features(self, df, fit_scaler=True):
        """Prepare features for training with optional feature engineering"""
        # Apply feature engineering if enabled
        if self.use_feature_engineering:
            df_processed = self.engineer_features(df)
            # Get all numeric columns except label columns
            feature_cols = [col for col in df_processed.columns 
                          if col not in ['label', 'label_encoded'] and 
                          df_processed[col].dtype in ['float64', 'int64']]
            X = df_processed[feature_cols]
        else:
            X = df[self.feature_columns]

        if fit_scaler:
            X_scaled = self.scaler.fit_transform(X)
            if self.use_feature_engineering:
                self.feature_columns = feature_cols  # Update feature columns
        else:
            X_scaled = self.scaler.transform(X)

        return X_scaled

    def get_feature_names(self):
        """Get feature column names"""
        return self.feature_columns

    def get_crop_names(self):
        """Get original crop names"""
        return self.label_encoder.classes_

    def save_preprocessor(self, file_path):
        """Save preprocessor objects"""
        preprocessor = {
            'label_encoder': self.label_encoder,
            'scaler': self.scaler,
            'feature_columns': self.feature_columns
        }
        joblib.dump(preprocessor, file_path)

    def load_preprocessor(self, file_path):
        """Load preprocessor objects"""
        preprocessor = joblib.load(file_path)
        self.label_encoder = preprocessor['label_encoder']
        self.scaler = preprocessor['scaler']
        self.feature_columns = preprocessor['feature_columns']