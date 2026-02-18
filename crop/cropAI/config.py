import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    # OpenWeather API Configuration
    OPENWEATHER_API_KEY = os.getenv('OPENWEATHER_API_KEY', 'your_api_key_here')
    OPENWEATHER_BASE_URL = "http://api.openweathermap.org/data/2.5/weather"

    # Model Configuration
    MODEL_PATH = "models/crop_model.pkl"
    DATA_PATH = "data/Crop_recommendation.csv"

    # App Configuration
    DEBUG = True
    SECRET_KEY = os.getenv('SECRET_KEY', 'dev-secret-key')