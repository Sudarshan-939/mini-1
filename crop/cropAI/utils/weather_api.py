import requests
from config import Config


class WeatherAPI:
    def __init__(self):
        self.api_key = Config.OPENWEATHER_API_KEY
        self.base_url = Config.OPENWEATHER_BASE_URL

    def get_weather_data(self, city_name, country_code='IN'):
        """Fetch current weather data from OpenWeather API"""
        try:
            params = {
                'q': f"{city_name},{country_code}",
                'appid': self.api_key,
                'units': 'metric'
            }

            response = requests.get(self.base_url, params=params, timeout=10)
            response.raise_for_status()

            data = response.json()

            # Extract relevant weather information
            weather_data = {
                'temperature': data['main']['temp'],
                'humidity': data['main']['humidity'],
                'pressure': data['main']['pressure'],
                'rainfall': self._get_rainfall_data(data),
                'weather_main': data['weather'][0]['main'],
                'weather_description': data['weather'][0]['description'],
                'city_name': data['name'],
                'country': data['sys']['country']
            }

            return weather_data

        except requests.exceptions.RequestException as e:
            print(f"Weather API Error: {e}")
            return self._get_fallback_weather_data(city_name)

    def _get_rainfall_data(self, data):
        """Extract rainfall data from API response"""
        if 'rain' in data:
            return data['rain'].get('1h', 0) * 25.4  # Convert mm to approximate
        return 0

    def _get_fallback_weather_data(self, city_name):
        """Provide fallback weather data when API fails"""
        print(f"Using fallback data for {city_name}")
        # Average values for Indian agriculture
        return {
            'temperature': 25.0,
            'humidity': 70.0,
            'rainfall': 150.0,
            'pressure': 1013,
            'weather_main': 'Clear',
            'weather_description': 'clear sky',
            'city_name': city_name,
            'country': 'IN'
        }