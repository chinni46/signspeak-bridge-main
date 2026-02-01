"""Test script for the Sign Language Recognition API.

Demonstrates how to use both endpoints for prediction.
"""

import base64
import json
import requests
from pathlib import Path

# API base URL
BASE_URL = "http://localhost:8000"


def test_health():
    """Test the health endpoint."""
    response = requests.get(f"{BASE_URL}/health")
    print("Health Check:")
    print(json.dumps(response.json(), indent=2))
    print()


def test_root():
    """Test the root endpoint."""
    response = requests.get(f"{BASE_URL}/")
    print("API Info:")
    print(json.dumps(response.json(), indent=2))
    print()


def test_predict_base64():
    """Test prediction with base64 encoded image."""
    # Create a dummy base64 image (you would use a real image)
    dummy_image = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
    
    payload = {
        "image_base64": dummy_image,
        "selected_language": "ASL"
    }
    
    response = requests.post(f"{BASE_URL}/predict", json=payload)
    print("Base64 Prediction:")
    print(json.dumps(response.json(), indent=2))
    print()


def test_predict_file():
    """Test prediction with file upload."""
    # This would require a real image file
    print("File Upload Prediction:")
    print("Use curl or Postman to test file upload:")
    print('curl -X POST "http://localhost:8000/predict/file" -F "image_file=@test_image.jpg" -F "selected_language=ASL"')
    print()


if __name__ == "__main__":
    print("Testing Sign Language Recognition API")
    print("=" * 50)
    
    try:
        test_health()
        test_root()
        test_predict_base64()
        test_predict_file()
    except requests.exceptions.ConnectionError:
        print("Error: Could not connect to the API server.")
        print("Make sure the server is running: python main.py")
    except Exception as e:
        print(f"Error: {e}")
