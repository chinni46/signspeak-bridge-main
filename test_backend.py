import requests
import base64
import json

# Create a simple test image (1x1 pixel)
test_image_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/5+hHgAHggJ/PchI7wAAAABJRU5ErkJggg=="

# Test the backend
url = "http://127.0.0.1:8000/predict"
data = {
    "selected_language": "ASL",
    "image_base64": test_image_b64
}

try:
    response = requests.post(url, json=data, timeout=10)
    print(f"Status Code: {response.status_code}")
    print(f"Response: {response.json()}")
except Exception as e:
    print(f"Error: {e}")
