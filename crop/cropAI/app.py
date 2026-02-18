from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import numpy as np
import joblib
from models import CropRecommendationModel
from utils.weather_api import WeatherAPI
from utils.data_processor import DataProcessor
from config import Config

app = Flask(__name__)
CORS(app)
app.config.from_object(Config)

# Global variables
crop_model = None
weather_api = None


def load_model():
    """Load the trained model"""
    global crop_model, weather_api
    try:
        crop_model = CropRecommendationModel()
        crop_model.load_model(Config.MODEL_PATH)
        weather_api = WeatherAPI()
        print("Model and weather API loaded successfully")
    except Exception as e:
        print(f"Error loading model: {e}")
        raise e


# Load model when app starts
load_model()


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get form data
        N = float(request.form['nitrogen'])
        P = float(request.form['phosphorus'])
        K = float(request.form['potassium'])
        ph = float(request.form['ph'])

        # Get weather data
        city_name = request.form.get('city', 'Mumbai')
        use_weather_api = request.form.get('use_weather_api', 'false') == 'true'

        if use_weather_api:
            weather_data = weather_api.get_weather_data(city_name)
            temperature = weather_data['temperature']
            humidity = weather_data['humidity']
            rainfall = weather_data['rainfall']
            weather_info = {
                'city': weather_data['city_name'],
                'temperature': temperature,
                'humidity': humidity,
                'rainfall': rainfall,
                'weather': weather_data['weather_description']
            }
        else:
            temperature = float(request.form.get('temperature', 25.0))
            humidity = float(request.form.get('humidity', 70.0))
            rainfall = float(request.form.get('rainfall', 150.0))
            weather_info = None

        # Prepare input features
        input_features = np.array([[N, P, K, temperature, humidity, ph, rainfall]])

        # Make prediction
        prediction_encoded = crop_model.predict(input_features)[0]
        prediction_proba = crop_model.predict_proba(input_features)[0]

        # Get crop names
        predicted_crop = crop_model.data_processor.label_encoder.inverse_transform([prediction_encoded])[0]

        # Get top 5 recommendations
        top_5_indices = np.argsort(prediction_proba)[-5:][::-1]
        top_5_crops = crop_model.data_processor.label_encoder.inverse_transform(top_5_indices)
        top_5_probabilities = prediction_proba[top_5_indices]

        recommendations = []
        for crop, prob in zip(top_5_crops, top_5_probabilities):
            recommendations.append({
                'crop': crop,
                'probability': round(prob * 100, 2)
            })

        result = {
            'success': True,
            'recommended_crop': predicted_crop,
            'confidence': round(prediction_proba[prediction_encoded] * 100, 2),
            'top_recommendations': recommendations,
            'input_parameters': {
                'N': N, 'P': P, 'K': K, 'ph': ph,
                'temperature': temperature,
                'humidity': humidity,
                'rainfall': rainfall
            },
            'weather_info': weather_info
        }

        return render_template('result.html', result=result)

    except Exception as e:
        return render_template('result.html',
                               result={'success': False, 'error': str(e)})


@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for predictions"""
    try:
        data = request.get_json()

        N = float(data['nitrogen'])
        P = float(data['phosphorus'])
        K = float(data['potassium'])
        ph = float(data['ph'])
        
        # Get weather data
        city_name = data.get('city', 'Mumbai')
        use_weather_api = data.get('use_weather_api', False)

        if use_weather_api:
            try:
                weather_data = weather_api.get_weather_data(city_name)
                temperature = weather_data['temperature']
                humidity = weather_data['humidity']
                rainfall = weather_data['rainfall']
                weather_info = {
                    'city': weather_data['city_name'],
                    'temperature': temperature,
                    'humidity': humidity,
                    'rainfall': rainfall,
                    'weather': weather_data['weather_description']
                }
            except Exception as e:
                # Fallback if weather API fails
                print(f"Weather API error: {e}")
                temperature = float(data.get('temperature', 25.0))
                humidity = float(data.get('humidity', 70.0))
                rainfall = float(data.get('rainfall', 150.0))
                weather_info = None
        else:
            temperature = float(data.get('temperature', 25.0))
            humidity = float(data.get('humidity', 70.0))
            rainfall = float(data.get('rainfall', 150.0))
            weather_info = None

        input_features = np.array([[N, P, K, temperature, humidity, ph, rainfall]])

        prediction_encoded = crop_model.predict(input_features)[0]
        prediction_proba = crop_model.predict_proba(input_features)[0]
        predicted_crop = crop_model.data_processor.label_encoder.inverse_transform([prediction_encoded])[0]

        # Get top 5 recommendations
        top_5_indices = np.argsort(prediction_proba)[-5:][::-1]
        top_5_crops = crop_model.data_processor.label_encoder.inverse_transform(top_5_indices)
        top_5_probabilities = prediction_proba[top_5_indices]

        recommendations = []
        for crop, prob in zip(top_5_crops, top_5_probabilities):
            recommendations.append({
                'crop': crop,
                'probability': round(prob * 100, 2)
            })

        return jsonify({
            'success': True,
            'recommended_crop': predicted_crop,
            'confidence': round(prediction_proba[prediction_encoded] * 100, 2),
            'top_recommendations': recommendations,
            'input_parameters': {
                'N': N, 'P': P, 'K': K, 'ph': ph,
                'temperature': temperature,
                'humidity': humidity,
                'rainfall': rainfall
            },
            'weather_info': weather_info
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


if __name__ == '__main__':
    load_model()
    app.run(debug=Config.DEBUG, host='0.0.0.0', port=5000)