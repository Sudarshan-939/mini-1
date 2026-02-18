document.addEventListener('DOMContentLoaded', function () {
    const useWeatherApi = document.getElementById('useWeatherApi');
    const cityGroup = document.getElementById('cityGroup');
    const manualWeather = document.getElementById('manualWeather');
    const cropForm = document.getElementById('cropForm');
    const formSection = document.getElementById('form-section');
    const resultsSection = document.getElementById('results-section');
    const backBtn = document.getElementById('back-btn');

    // Toggle weather input visibility
    function toggleWeatherInputs() {
        if (useWeatherApi.checked) {
            cityGroup.style.display = 'block';
            manualWeather.style.display = 'none';
        } else {
            cityGroup.style.display = 'none';
            manualWeather.style.display = 'block';
        }
    }

    // Initialize
    toggleWeatherInputs();

    // Event listeners
    useWeatherApi.addEventListener('change', toggleWeatherInputs);

    // Back button
    if (backBtn) {
        backBtn.addEventListener('click', function () {
            resultsSection.style.display = 'none';
            formSection.style.display = 'block';
        });
    }

    // Form validation and Submission
    cropForm.addEventListener('submit', function (e) {
        e.preventDefault(); // Always prevent default submission for SPA

        let isValid = true;
        const inputs = cropForm.querySelectorAll('input[required]');

        inputs.forEach(input => {
            if (!input.value) {
                isValid = false;
                input.style.borderColor = '#e53e3e';
            } else {
                input.style.borderColor = '#e2e8f0';
            }
        });

        if (!isValid) {
            alert('Please fill in all required fields.');
            return;
        }

        // Add range validation
        // ... (existing validation logic included implicitly or explicitly below)

        // If valid, call API
        submitPrediction();
    });

    // Add input validation for ranges
    function validateRange(input, min, max) {
        const value = parseFloat(input.value);
        if (value < min || value > max) {
            input.style.borderColor = '#e53e3e';
            return false;
        } else {
            input.style.borderColor = '#e2e8f0';
            return true;
        }
    }

    // Add range validation to inputs
    const nitrogenInput = document.getElementById('nitrogen');
    const phosphorusInput = document.getElementById('phosphorus');
    const potassiumInput = document.getElementById('potassium');
    const phInput = document.getElementById('ph');

    if (nitrogenInput) {
        nitrogenInput.addEventListener('blur', () => validateRange(nitrogenInput, 0, 140));
    }
    if (phosphorusInput) {
        phosphorusInput.addEventListener('blur', () => validateRange(phosphorusInput, 0, 145));
    }
    if (potassiumInput) {
        potassiumInput.addEventListener('blur', () => validateRange(potassiumInput, 0, 205));
    }
    if (phInput) {
        phInput.addEventListener('blur', () => validateRange(phInput, 3.5, 9.5));
    }

    async function submitPrediction() {
        const formData = new FormData(cropForm);
        const data = {};

        // Convert FormData to JSON object, handling types
        data.nitrogen = parseFloat(formData.get('nitrogen'));
        data.phosphorus = parseFloat(formData.get('phosphorus'));
        data.potassium = parseFloat(formData.get('potassium'));
        data.ph = parseFloat(formData.get('ph'));
        data.city = formData.get('city');
        data.use_weather_api = document.getElementById('useWeatherApi').checked;

        if (!data.use_weather_api) {
            data.temperature = parseFloat(formData.get('temperature'));
            data.humidity = parseFloat(formData.get('humidity'));
            data.rainfall = parseFloat(formData.get('rainfall'));
        }

        const submitBtn = cropForm.querySelector('.submit-btn');
        const originalText = submitBtn.innerText;
        submitBtn.innerText = 'Analyzing...';
        submitBtn.disabled = true;

        try {
            // Assume API is at port 5000 on localhost
            const response = await fetch('http://localhost:5000/api/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(data)
            });

            const result = await response.json();

            if (result.success) {
                displayResults(result);
            } else {
                alert('Error: ' + result.error);
            }
        } catch (error) {
            console.error('Error:', error);
            alert('Failed to connect to the server. Make sure the backend is running.');
        } finally {
            submitBtn.innerText = originalText;
            submitBtn.disabled = false;
        }
    }

    function displayResults(data) {
        // Hide form, show results
        formSection.style.display = 'none';
        resultsSection.style.display = 'block';

        // Populate Main Result
        document.getElementById('rec-crop-name').innerText = data.recommended_crop;
        document.getElementById('rec-confidence').innerText = `Confidence: ${data.confidence}%`;

        // Populate Input Params
        document.getElementById('res-n').innerText = data.input_parameters.N + ' kg/ha';
        document.getElementById('res-p').innerText = data.input_parameters.P + ' kg/ha';
        document.getElementById('res-k').innerText = data.input_parameters.K + ' kg/ha';
        document.getElementById('res-ph').innerText = data.input_parameters.ph;
        document.getElementById('res-input-temp').innerText = data.input_parameters.temperature + '°C';
        document.getElementById('res-input-humidity').innerText = data.input_parameters.humidity + '%';
        document.getElementById('res-input-rainfall').innerText = data.input_parameters.rainfall + ' mm';

        // Populate Weather Info
        const weatherBox = document.getElementById('weather-info-box');
        if (data.weather_info) {
            weatherBox.style.display = 'block';
            document.getElementById('res-city').innerText = data.weather_info.city;
            document.getElementById('res-temp').innerText = data.weather_info.temperature + '°C';
            document.getElementById('res-humidity').innerText = data.weather_info.humidity + '%';
            document.getElementById('res-rainfall').innerText = (Math.round(data.weather_info.rainfall * 100) / 100) + ' mm';
            document.getElementById('res-weather').innerText = data.weather_info.weather;
        } else {
            weatherBox.style.display = 'none';
        }

        // Populate Alternatives
        const altContainer = document.getElementById('alt-recommendations');
        altContainer.innerHTML = ''; // Clear previous content

        if (data.top_recommendations && data.top_recommendations.length > 0) {
            data.top_recommendations.forEach((rec, index) => {
                const cardClass = index === 0 ? 'secondary' : 'tertiary'; // First one (main) usually separate, but if list includes it, handle logic.
                // data.top_recommendations likely includes the main one at index 0 or not? 
                // app.py logic: top_5 based on probability. The main prediction is the argmax. So top_5[0] IS the main prediction usually.
                // But the main card is already shown. The loop logic in result.html was:
                /*
                {% for rec in result.top_recommendations %}
                        <div class="recommendation-card {% if loop.index == 1 %}secondary{% else %}tertiary{% endif %}">
                */
                // Wait, result.html loop.index is 1-based.
                // So all top 5 are shown in the grid.

                const card = document.createElement('div');
                card.className = `recommendation-card ${index === 0 ? 'secondary' : 'tertiary'}`;

                const rank = document.createElement('div');
                rank.className = 'crop-rank';
                rank.innerText = '#' + (index + 1);

                const name = document.createElement('div');
                name.className = 'crop-name';
                name.innerText = rec.crop;

                const conf = document.createElement('div');
                conf.className = 'confidence';
                conf.innerText = rec.probability + '%';

                card.appendChild(rank);
                card.appendChild(name);
                card.appendChild(conf);

                altContainer.appendChild(card);
            });
        } else {
            altContainer.innerHTML = '<p>No alternative recommendations available.</p>';
        }
    }
});