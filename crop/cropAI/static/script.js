document.addEventListener('DOMContentLoaded', function() {
    const useWeatherApi = document.getElementById('useWeatherApi');
    const cityGroup = document.getElementById('cityGroup');
    const manualWeather = document.getElementById('manualWeather');
    const cropForm = document.getElementById('cropForm');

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

    // Form validation
    cropForm.addEventListener('submit', function(e) {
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
            e.preventDefault();
            alert('Please fill in all required fields.');
        }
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
});