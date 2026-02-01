"""FastAPI Example for Multi-Language Sign Language Recognition.

This example demonstrates how to integrate the updated inference pipeline
with FastAPI endpoints supporting dynamic language selection.

Key Features:
- POST /predict - JSON image data with language selection
- POST /predict/file - Multipart file upload with language selection
- Dynamic model loading based on selected language
- Thread-safe inference for concurrent requests
- Proper error handling and validation

Run this example with:
    pip install fastapi uvicorn python-multipart
    python fastapi_example.py

Then test with:
    curl -X POST "http://localhost:8000/predict" \
         -H "Content-Type: application/json" \
         -d '{"selected_language": "ASL", "confidence_threshold": 0.75}'
"""

from __future__ import annotations

import base64
import io
import logging
from typing import Dict, Union

import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from predict import get_predictor

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Multi-Language Sign Language Recognition API",
    description="Sign Language Recognition with dynamic language model selection",
    version="2.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize predictor
predictor = get_predictor()


class PredictionRequest(BaseModel):
    """Request model for sign language prediction."""
    selected_language: str = Field(
        ..., 
        description="Target language: ASL, ISL, or BSL",
        regex="^(ASL|ISL|BSL)$"
    )
    confidence_threshold: float = Field(
        0.75,
        ge=0.0,
        le=1.0,
        description="Minimum confidence for valid predictions"
    )
    image_data: str = Field(
        None,
        description="Base64 encoded image data (optional, use file upload instead)"
    )


class PredictionResponse(BaseModel):
    """Response model for sign language prediction."""
    prediction: str = Field(
        ..., 
        description="Predicted alphabet letter (A-Z) or 'Unknown'"
    )
    confidence: float = Field(
        ..., 
        ge=0.0, 
        le=1.0,
        description="Prediction confidence score"
    )
    language: str = Field(
        ..., 
        description="Language used for prediction"
    )


class LanguageInfo(BaseModel):
    """Model for language information."""
    language: str
    num_classes: int
    img_size: tuple[int, int]
    channels: int
    class_names: list[str]


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    available_languages: list[str]
    cache_status: Dict[str, Dict]


def decode_base64_image(base64_string: str) -> np.ndarray:
    """Decode base64 image string to numpy array.
    
    Args:
        base64_string: Base64 encoded image string
        
    Returns:
        Numpy array in BGR format
        
    Raises:
        ValueError: If image decoding fails
    """
    try:
        # Remove data URL prefix if present
        if "," in base64_string:
            base64_string = base64_string.split(",", 1)[1]
        
        # Decode base64
        image_bytes = base64.b64decode(base64_string)
        
        # Convert to numpy array
        image_array = np.frombuffer(image_bytes, dtype=np.uint8)
        
        # Decode image (assuming JPEG/PNG)
        import cv2
        image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
        
        if image is None:
            raise ValueError("Failed to decode image")
        
        return image
        
    except Exception as e:
        raise ValueError(f"Image decoding failed: {e}") from e


@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Multi-Language Sign Language Recognition API",
        "version": "2.0.0",
        "endpoints": {
            "predict": "/predict",
            "predict_file": "/predict/file", 
            "languages": "/languages",
            "health": "/health"
        }
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint with system status."""
    try:
        available_languages = predictor.get_available_languages()
        cache_status = predictor.get_cache_status()
        
        return HealthResponse(
            status="healthy",
            available_languages=available_languages,
            cache_status=cache_status
        )
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=500, detail="Health check failed")


@app.get("/languages", response_model=list[str])
async def get_available_languages():
    """Get list of available sign language models."""
    try:
        return predictor.get_available_languages()
    except Exception as e:
        logger.error(f"Failed to get languages: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve languages")


@app.get("/languages/{language}", response_model=LanguageInfo)
async def get_language_info(language: str):
    """Get detailed information about a specific language model."""
    try:
        if not predictor.registry.is_language_supported(language):
            raise HTTPException(
                status_code=404, 
                detail=f"Language '{language}' not supported"
            )
        
        info = predictor.get_model_info(language)
        return LanguageInfo(**info)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get language info for {language}: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve language info")


@app.post("/predict", response_model=PredictionResponse)
async def predict_sign_json(request: PredictionRequest):
    """Predict sign language from base64 encoded image data.
    
    Args:
        request: Prediction request with image data and language selection
        
    Returns:
        Prediction result with confidence score
    """
    try:
        # Validate language
        if not predictor.registry.is_language_supported(request.selected_language):
            raise HTTPException(
                status_code=400,
                detail=f"Language '{request.selected_language}' not supported. "
                       f"Available: {predictor.get_available_languages()}"
            )
        
        # Decode image
        if not request.image_data:
            raise HTTPException(
                status_code=400,
                detail="image_data is required for JSON predictions"
            )
        
        roi_bgr = decode_base64_image(request.image_data)
        
        # Make prediction
        result = predictor.predict_from_roi(
            roi_bgr=roi_bgr,
            selected_language=request.selected_language,
            confidence_threshold=request.confidence_threshold
        )
        
        return PredictionResponse(**result)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")


@app.post("/predict/file", response_model=PredictionResponse)
async def predict_sign_file(
    selected_language: str,
    confidence_threshold: float = 0.75,
    file: UploadFile = File(...)
):
    """Predict sign language from uploaded file.
    
    Args:
        selected_language: Target language (ASL, ISL, BSL)
        confidence_threshold: Minimum confidence for valid predictions
        file: Image file to process
        
    Returns:
        Prediction result with confidence score
    """
    try:
        # Validate language
        if not predictor.registry.is_language_supported(selected_language):
            raise HTTPException(
                status_code=400,
                detail=f"Language '{selected_language}' not supported. "
                       f"Available: {predictor.get_available_languages()}"
            )
        
        # Validate confidence threshold
        if not 0.0 <= confidence_threshold <= 1.0:
            raise HTTPException(
                status_code=400,
                detail="confidence_threshold must be between 0.0 and 1.0"
            )
        
        # Read and decode file
        contents = await file.read()
        image_array = np.frombuffer(contents, dtype=np.uint8)
        
        import cv2
        image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
        
        if image is None:
            raise HTTPException(
                status_code=400,
                detail="Failed to decode uploaded image"
            )
        
        # Make prediction
        result = predictor.predict_from_roi(
            roi_bgr=image,
            selected_language=selected_language,
            confidence_threshold=confidence_threshold
        )
        
        return PredictionResponse(**result)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"File prediction failed: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")


@app.post("/preload")
async def preload_models(languages: list[str] = None):
    """Preload models to reduce first-request latency.
    
    Args:
        languages: List of languages to preload. If empty, loads all.
        
    Returns:
        Status message
    """
    try:
        predictor.preload_models(languages)
        
        if languages:
            return {"status": f"Preloaded models for: {', '.join(languages)}"}
        else:
            return {"status": "Preloaded all available models"}
            
    except Exception as e:
        logger.error(f"Preload failed: {e}")
        raise HTTPException(status_code=500, detail="Preload failed")


if __name__ == "__main__":
    import uvicorn
    
    print("🚀 Starting Multi-Language Sign Language Recognition API")
    print("📚 Available endpoints:")
    print("  GET  /")
    print("  GET  /health")
    print("  GET  /languages")
    print("  GET  /languages/{language}")
    print("  POST /predict")
    print("  POST /predict/file")
    print("  POST /preload")
    print("\n🌐 API will be available at: http://localhost:8000")
    print("📖 Documentation at: http://localhost:8000/docs")
    
    uvicorn.run(app, host="0.0.0.0", port=8000)
