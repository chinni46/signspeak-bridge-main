# Sign Language Recognition API

Production-ready FastAPI backend for sign language alphabet recognition with language-aware filtering.

## Features

- **CPU-only inference** - Optimized for production deployment
- **Language-aware filtering** - Supports ASL and ISL with automatic language detection
- **Multiple input formats** - Base64 strings and file uploads
- **Production-ready** - Comprehensive error handling, CORS support, and API documentation
- **Reusable ML logic** - Imports existing preprocessing and prediction utilities

## API Endpoints

### `GET /`
Returns API information and model details.

### `GET /health`
Health check endpoint to verify server status and model loading.

### `POST /predict`
Predict sign language from base64 encoded image.

**Request:**
```json
{
  "image_base64": "base64-encoded-image-string",
  "selected_language": "ASL"
}
```

**Response:**
```json
{
  "prediction": "A",
  "confidence": 0.95,
  "language": "ASL", 
  "timestamp": "2026-01-03T16:24:23.187503+00:00"
}
```

### `POST /predict/file`
Predict sign language from uploaded image file.

**Form Data:**
- `image_file`: Image file (jpg, png, etc.)
- `selected_language`: "ASL" or "ISL"

**Response:** Same as `/predict` endpoint.

## Setup

1. **Install dependencies:**
```bash
# Using the existing virtual environment
pip install -r requirements.txt

# Or manually:
pip install fastapi uvicorn[standard] python-multipart pillow pydantic
```

2. **Ensure model is trained:**
```bash
cd ml
python train.py  # If model not already trained
```

3. **Start the server:**
```bash
python main.py
```

The server will start on `http://localhost:8000`

## API Documentation

Once the server is running:
- **Swagger UI**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`

## Usage Examples

### Python Client
```python
import requests
import base64

# Base64 image prediction
with open("sign_image.jpg", "rb") as f:
    image_data = base64.b64encode(f.read()).decode()

response = requests.post("http://localhost:8000/predict", json={
    "image_base64": image_data,
    "selected_language": "ASL"
})

result = response.json()
print(f"Prediction: {result['prediction']}")
print(f"Confidence: {result['confidence']:.2f}")
```

### curl Examples
```bash
# Base64 prediction
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "image_base64": "base64-encoded-image",
    "selected_language": "ASL"
  }'

# File upload prediction  
curl -X POST "http://localhost:8000/predict/file" \
  -F "image_file=@sign_image.jpg" \
  -F "selected_language=ASL"

# Health check
curl -X GET "http://localhost:8000/health"
```

## Language Filtering

The API automatically applies language-aware filtering:

1. **Confidence threshold** (default: 0.70) - Low confidence returns "Unknown"
2. **Language matching** - If detected language ≠ selected language, returns "Unknown"
3. **Valid predictions** - Returns alphabet letter only (A, B, C, etc.)

## Error Handling

The API provides comprehensive error handling:

- **400 Bad Request**: Invalid image format, unsupported language, etc.
- **500 Internal Server**: Model prediction failures, server errors
- **JSON responses** with clear error messages

## Production Deployment

For production deployment:

1. **Use a production ASGI server:**
```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4
```

2. **Configure CORS appropriately:**
```python
# In main.py, update CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://yourdomain.com"],  # Specific domains
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
```

3. **Add authentication** (if needed)
4. **Set up monitoring and logging**
5. **Use environment variables** for configuration

## Model Information

- **Model**: CNN trained on ASL/ISL alphabet signs
- **Input size**: 96x96 RGB images
- **Classes**: 64 (ASL_A-Z, ISL_A-Z)
- **Languages**: ASL, ISL
- **Format**: TensorFlow Keras (.h5)

## Testing

Run the test script to verify API functionality:
```bash
python test_api.py
```

## Architecture

```
backend/
├── main.py              # FastAPI application
├── requirements.txt     # Python dependencies
├── test_api.py         # API test script
└── ml/                 # ML module
    ├── saved_model/    # Trained model and metadata
    ├── realtime_predict.py  # Reusable ML utilities
    └── ...
```

The API imports reusable utilities from the existing ML module to avoid code duplication while maintaining clean separation of concerns.
