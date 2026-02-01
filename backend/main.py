"""FastAPI backend for sign language recognition.

Exposes the trained CNN model through a REST API endpoint for external clients.
"""

from __future__ import annotations

import base64
import io
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, HTTPException, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel, Field

# Import reusable logic from existing ML module
import sys
sys.path.append(str(Path(__file__).parent / "ml"))

try:
    from realtime_predict import (
        _parse_language_and_alphabet,
        _load_metadata,
        _preprocess_roi,
        HandDetector,
        ROIAggregator,
        InferenceGate,
        LanguagePolicy,
    )
except ImportError as e:
    raise ImportError(
        "Could not import ML utilities from backend/ml. "
        "Ensure realtime_predict.py exists in the ml directory."
    ) from e


# Pydantic models for request/response
class PredictionRequest(BaseModel):
    """Request model for base64 image prediction."""
    image_base64: str = Field(..., description="Base64 encoded image string")
    selected_language: str = Field(..., description="Selected language: ASL, ISL, or BSL")


class PredictionResponse(BaseModel):
    """Response model for prediction results."""
    prediction: str = Field(..., description="Predicted alphabet letter or 'Unknown'")
    confidence: float = Field(..., description="Confidence score between 0.0 and 1.0")
    language: str = Field(..., description="Language used for filtering")
    timestamp: str = Field(..., description="ISO-8601 timestamp of prediction")


# Global variables for model and metadata (loaded once at startup)
model = None
labels_meta = None
label_to_language = None
label_to_alphabet = None
class_names = None
img_size = None
channels = None

# Global variables for hand detection and gating
hand_detector = None
roi_aggregator = None
inference_gate = None


def _decode_base64_image(image_base64: str) -> np.ndarray:
    """Decode base64 image string to BGR numpy array.
    
    Args:
        image_base64: Base64 encoded image string
        
    Returns:
        BGR numpy array image
        
    Raises:
        ValueError: If image cannot be decoded
    """
    try:
        # Remove data URL prefix if present
        if "," in image_base64:
            image_base64 = image_base64.split(",", 1)[1]
        
        # Decode base64
        image_bytes = base64.b64decode(image_base64)
        
        # Convert to PIL Image and then to numpy array
        image = Image.open(io.BytesIO(image_bytes))
        
        # Convert to RGB first, then to BGR for OpenCV compatibility
        if image.mode != "RGB":
            image = image.convert("RGB")
        
        # Convert to numpy array (RGB)
        image_array = np.array(image)
        
        # Convert RGB to BGR for compatibility with preprocessing
        image_bgr = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR) if len(image_array.shape) == 3 else image_array
        
        return image_bgr
        
    except Exception as e:
        raise ValueError(f"Failed to decode base64 image: {e}")


def _decode_upload_file(image_file: UploadFile) -> np.ndarray:
    """Decode uploaded file to BGR numpy array.
    
    Args:
        image_file: Uploaded image file
        
    Returns:
        BGR numpy array image
        
    Raises:
        ValueError: If image cannot be decoded
    """
    try:
        # Read file bytes
        image_bytes = image_file.file.read()
        
        # Convert to PIL Image
        image = Image.open(io.BytesIO(image_bytes))
        
        # Convert to RGB first, then to BGR for OpenCV compatibility
        if image.mode != "RGB":
            image = image.convert("RGB")
        
        # Convert to numpy array (RGB)
        image_array = np.array(image)
        
        # Convert RGB to BGR for compatibility with preprocessing
        image_bgr = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR) if len(image_array.shape) == 3 else image_array
        
        return image_bgr
        
    except Exception as e:
        raise ValueError(f"Failed to decode uploaded image: {e}")


def _apply_language_filtering(
    full_label: str,
    confidence: float,
    selected_language: str,
    confidence_threshold: float = 0.50,
) -> Tuple[str, str]:
    """Apply language filtering to prediction results.
    
    Args:
        full_label: Full model prediction label (e.g., "ASL_A")
        confidence: Confidence score
        selected_language: User-selected language ("ASL" or "ISL")
        confidence_threshold: Minimum confidence threshold
        
    Returns:
        Tuple of (display_label, detected_language)
    """
    if confidence < confidence_threshold:
        return "Unknown", ""
    
    pred_lang = label_to_language.get(full_label)
    if not pred_lang:
        pred_lang, _ = _parse_language_and_alphabet(full_label)
    
    if pred_lang.upper() != selected_language.upper():
        return "Unknown", pred_lang
    
    alphabet = label_to_alphabet.get(full_label)
    if not alphabet:
        _, alphabet = _parse_language_and_alphabet(full_label)
    
    if not alphabet:
        return "Unknown", pred_lang
    
    return alphabet, pred_lang


def _predict_image(image_bgr: np.ndarray, selected_language: str) -> Tuple[str, float, str]:
    """Run prediction on a single image with proper hand detection and gating.
    
    Args:
        image_bgr: Input image in BGR format
        selected_language: Selected language for filtering ("ASL", "ISL", or "BSL")
        
    Returns:
        Tuple of (prediction, confidence, detected_language)
    """
    global hand_detector, roi_aggregator, inference_gate
    
    try:
        # Detect hands in image with lower thresholds
        hand_landmarks, detection_mode = hand_detector.detect_hands(image_bgr)
        
        # Use full frame if no hands detected, otherwise use ROI
        if len(hand_landmarks) > 0:
            roi, roi_status = roi_aggregator.extract_roi(
                image_bgr, hand_landmarks, selected_language
            )
        else:
            roi = image_bgr
            roi_status = "Using full frame (no hands detected)"
        
        # Validate hand presence according to language requirements
        hand_valid, hand_status = inference_gate.validate_hand_presence(
            hand_landmarks, selected_language
        )
        
        # For ASL, proceed with any number of hands detected
        # For ISL/BSL, require 2 hands
        if selected_language == "ASL" and len(hand_landmarks) >= 1:
            hand_valid = True
            hand_status = "OK"
        elif selected_language in ["ISL", "BSL"] and len(hand_landmarks) >= 2:
            hand_valid = True
            hand_status = "OK"
        
        if not hand_valid:
            # Return gating status instead of running inference
            print(f"Hand gating: {hand_status} for {selected_language}")
            return hand_status, 0.0, ""
        
        if roi is None:
            # ROI extraction failed
            print(f"ROI extraction failed: {roi_status}")
            return roi_status, 0.0, ""
        
        # Validate ROI quality
        roi_valid, roi_status_msg = inference_gate.validate_roi(roi)
        
        if not roi_valid:
            print(f"ROI validation failed: {roi_status_msg}")
            return roi_status_msg, 0.0, ""
        
        # Preprocess the ROI for inference
        x = _preprocess_roi(roi, img_size=img_size, channels=channels)
        probs = model(x, training=False)[0].numpy()
        probs = np.array(probs, dtype=np.float32)
        
        # Get prediction
        pred_idx = int(np.argmax(probs))
        pred_conf = float(probs[pred_idx])
        pred_full_label = class_names[pred_idx] if pred_idx < len(class_names) else ""
        
        # Debug logging
        print(f"Raw prediction: {pred_full_label} (confidence: {pred_conf:.3f})")
        top_3_indices = np.argsort(probs)[-3:][::-1]
        print(f"Top 3 predictions: {[(class_names[i] if i < len(class_names) else 'Unknown', probs[i]) for i in top_3_indices]}")
        
        # Apply language filtering with confidence threshold
        language_policy = LanguagePolicy.get_policy(selected_language)
        confidence_threshold = language_policy["min_confidence"]
        
        prediction, detected_language = _apply_language_filtering(
            pred_full_label, pred_conf, selected_language, confidence_threshold
        )
        
        return prediction, pred_conf, detected_language
        
    except Exception as e:
        print(f"Error in prediction pipeline: {e}")
        return "Unknown", 0.0, ""


# Initialize FastAPI app
app = FastAPI(
    title="Sign Language Recognition API",
    description="Production-ready API for sign language alphabet recognition with language-aware filtering",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# Add CORS middleware for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event():
    """Load model and metadata once at startup."""
    global model, labels_meta, label_to_language, label_to_alphabet, class_names, img_size, channels
    global hand_detector, roi_aggregator, inference_gate
    
    try:
        # Force CPU-only execution
        try:
            tf.config.set_visible_devices([], "GPU")
        except Exception:
            pass  # Safe fallback
        
        # Load metadata
        labels_path = Path("ml/saved_model/labels.json")
        labels_meta = _load_metadata(labels_path)
        
        label_to_language = dict(labels_meta.get("label_to_language", {}))
        label_to_alphabet = dict(labels_meta.get("label_to_alphabet", {}))
        class_names = labels_meta["class_names"]
        img_size = tuple(labels_meta.get("img_size", [96, 96]))
        channels = int(labels_meta.get("channels", 3))
        
        # Load model
        model_path = Path("ml/saved_model/asl_model.h5")
        model = tf.keras.models.load_model(str(model_path))
        
        # Initialize hand detection components
        hand_detector = HandDetector()
        roi_aggregator = ROIAggregator(padding=20)
        inference_gate = InferenceGate(min_roi_size=80)
        
        print(f"✅ Model loaded successfully: {model_path}")
        print(f"✅ Classes loaded: {len(class_names)}")
        print(f"✅ Image size: {img_size}")
        print(f"✅ Languages supported: {labels_meta.get('languages', [])}")
        print(f"✅ Hand detection initialized")
        
    except Exception as e:
        print(f"❌ Failed to load model or metadata: {e}")
        raise


@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Sign Language Recognition API",
        "version": "1.0.0",
        "endpoints": {
            "predict": "/predict",
            "predict_file": "/predict/file",
            "docs": "/docs",
            "health": "/health"
        },
        "model_info": {
            "classes": len(class_names) if class_names else 0,
            "image_size": img_size if img_size else None,
            "languages": labels_meta.get("languages", []) if labels_meta else [],
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "metadata_loaded": labels_meta is not None,
        "timestamp": datetime.now(timezone.utc).isoformat()
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict_base64(request: PredictionRequest):
    """
    Predict sign language from base64 encoded image.
    
    Args:
        request: PredictionRequest with base64 image and selected language
        
    Returns:
        PredictionResponse with prediction results
        
    Raises:
        HTTPException: For invalid input or prediction errors
    """
    try:
        # Validate selected language
        if request.selected_language.upper() not in ["ASL", "ISL", "BSL"]:
            raise HTTPException(
                status_code=400,
                detail="selected_language must be 'ASL', 'ISL', or 'BSL'"
            )
        
        # Decode image
        image_bgr = _decode_base64_image(request.image_base64)
        
        # Run prediction
        prediction, confidence, detected_language = _predict_image(
            image_bgr, request.selected_language.upper()
        )
        
        return PredictionResponse(
            prediction=prediction,
            confidence=confidence,
            language=detected_language or request.selected_language,
            timestamp=datetime.now(timezone.utc).isoformat()
        )
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


@app.post("/predict/file", response_model=PredictionResponse)
async def predict_file(
    image_file: UploadFile,
    selected_language: str = Form(..., description="Selected language: ASL, ISL, or BSL")
):
    """
    Predict sign language from uploaded image file.
    
    Args:
        image_file: Uploaded image file
        selected_language: Selected language for filtering
        
    Returns:
        PredictionResponse with prediction results
        
    Raises:
        HTTPException: For invalid input or prediction errors
    """
    try:
        # Validate selected language
        if selected_language.upper() not in ["ASL", "ISL", "BSL"]:
            raise HTTPException(
                status_code=400,
                detail="selected_language must be 'ASL', 'ISL', or 'BSL'"
            )
        
        # Validate file type
        if not image_file.content_type or not image_file.content_type.startswith("image/"):
            raise HTTPException(
                status_code=400,
                detail="Uploaded file must be an image"
            )
        
        # Decode image
        image_bgr = _decode_upload_file(image_file)
        
        # Run prediction
        prediction, confidence, detected_language = _predict_image(
            image_bgr, selected_language.upper()
        )
        
        return PredictionResponse(
            prediction=prediction,
            confidence=confidence,
            language=detected_language or selected_language,
            timestamp=datetime.now(timezone.utc).isoformat()
        )
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info"
    )
