"""FastAPI backend for sign language recognition.

Exposes the trained CNN model through a REST API endpoint for external clients.
"""

from __future__ import annotations

import base64
import io
import json
import time
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Tuple, List, Deque
from collections import deque

import cv2
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, HTTPException, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel, Field

# Import reusable logic from existing ML module
import sys
sys.path.append(str(Path(__file__).parent.parent / "ml"))

try:
    from api_utils import (
        _parse_language_and_alphabet,
        _load_metadata,
        _preprocess_roi,
    )
    from hand_detector import HandDetector
except ImportError as e:
    raise ImportError(
        "Could not import ML utilities from backend/ml. "
        "Ensure api_utils.py and hand_detector.py exist in the ml directory."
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


# Configure structured logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global variables for model and metadata (loaded once at startup)
models = {}
model = None
labels_meta = None
label_to_language = None
label_to_alphabet = None
class_names = None
img_size = None
channels = None

# Prediction stabilization
class PredictionStabilizer:
    """Temporal smoothing for stable predictions"""
    
    def __init__(self, buffer_size: int = 8, confidence_threshold: float = 0.80):
        self.buffer_size = buffer_size
        self.confidence_threshold = confidence_threshold
        self.prediction_buffers: Dict[str, Deque] = {}
        self.last_stable_prediction = {"prediction": "Unknown", "confidence": 0.0, "language": ""}
        
    def add_prediction(self, prediction: str, confidence: float, language: str) -> Dict[str, any]:
        """Add prediction to buffer and return stabilized result"""
        buffer_key = f"{language}_{prediction}"
        
        if buffer_key not in self.prediction_buffers:
            self.prediction_buffers[buffer_key] = deque(maxlen=self.buffer_size)
            
        self.prediction_buffers[buffer_key].append({
            "prediction": prediction,
            "confidence": confidence,
            "timestamp": time.time()
        })
        
        # Check for stable prediction
        if len(self.prediction_buffers[buffer_key]) >= 3:  # Minimum 3 consistent predictions
            recent_predictions = list(self.prediction_buffers[buffer_key])
            
            # Check if predictions are consistent and meet confidence threshold
            if (all(p["prediction"] == prediction for p in recent_predictions) and
                all(p["confidence"] >= self.confidence_threshold for p in recent_predictions)):
                
                self.last_stable_prediction = {
                    "prediction": prediction,
                    "confidence": sum(p["confidence"] for p in recent_predictions) / len(recent_predictions),
                    "language": language
                }
                
                logger.info(f"Stable prediction: {prediction} (confidence: {self.last_stable_prediction['confidence']:.3f})")
                return self.last_stable_prediction
        
        # Return last stable prediction if recent confidence is low
        if confidence < self.confidence_threshold:
            return self.last_stable_prediction
            
        # Return current prediction for real-time feedback but mark as unstable
        return {
            "prediction": prediction,
            "confidence": confidence,
            "language": language,
            "stable": False
        }
    
    def clear_buffers(self):
        """Clear all prediction buffers"""
        self.prediction_buffers.clear()
        self.last_stable_prediction = {"prediction": "Unknown", "confidence": 0.0, "language": ""}

# Global stabilizer instances for each language
stabilizers = {
    "ASL": PredictionStabilizer(buffer_size=8, confidence_threshold=0.80),
    "ISL": PredictionStabilizer(buffer_size=8, confidence_threshold=0.75),
    "BSL": PredictionStabilizer(buffer_size=8, confidence_threshold=0.75)
}

# Global hand detector
hand_detector = None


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
    label_to_alphabet: Dict[str, str],
    confidence_threshold: float = 0.80,
) -> Tuple[str, str]:
    """Apply strict language filtering to prediction results.
    
    Args:
        full_label: Model prediction label (e.g., "A", "B", "C")
        confidence: Confidence score
        selected_language: User-selected language ("ASL", "ISL", or "BSL")
        label_to_alphabet: Mapping from labels to alphabet letters
        confidence_threshold: Minimum confidence threshold
        
    Returns:
        Tuple of (alphabet_prediction, detected_language)
    """
    logger.info(f"Raw prediction: {full_label} (confidence: {confidence:.3f}, selected_language: {selected_language})")
    
    # Since we're using language-specific models, the detected language is the selected language
    pred_lang = selected_language
    
    alphabet = label_to_alphabet.get(full_label)
    if not alphabet:
        logger.warning(f"Label '{full_label}' not found in label_to_alphabet mapping")
        return "Unknown", pred_lang
    
    # Apply strict confidence threshold
    if confidence < confidence_threshold:
        logger.info(f"Confidence {confidence:.3f} below threshold {confidence_threshold}")
        return "Unknown", pred_lang
    
    logger.info(f"Filtered prediction: {alphabet} (language: {pred_lang})")
    return alphabet, pred_lang


def _predict_image_with_hands(image_bgr: np.ndarray, selected_language: str) -> Tuple[str, float, str, Dict[str, Any]]:
    """Run prediction with two-hand gesture support and language-aware filtering.
    
    Args:
        image_bgr: Input image in BGR format
        selected_language: Selected language for filtering ("ASL", "ISL", or "BSL")
        
    Returns:
        Tuple of (prediction, confidence, detected_language, hand_info)
    """
    global hand_detector
    
    # Initialize hand detector if not already done
    if hand_detector is None:
        hand_detector = HandDetector(max_num_hands=2, min_detection_confidence=0.5)
        logger.info("Hand detector initialized")
    
    # Detect hands first
    hand_results = hand_detector.detect_hands(image_bgr)
    
    # Handle different hand detection scenarios
    if hand_results['hands_detected'] == 0:
        logger.info("No hands detected - returning Unknown")
        return "Unknown", 0.0, selected_language, hand_results
    
    elif hand_results['hands_detected'] == 1:
        logger.info("One hand detected - proceeding with single-hand prediction")
        # Extract ROI around the detected hand
        roi = hand_detector.extract_roi_from_hands(image_bgr, hand_results)
        if roi is None:
            return "Unknown", 0.0, selected_language, hand_results
        
        # Use ROI for prediction
        prediction, confidence, detected_language = _predict_image_internal(roi, selected_language)
        
    elif hand_results['hands_detected'] == 2:
        logger.info("Two hands detected - proceeding with two-hand prediction")
        # For two-hand signs, we might need a different approach
        # For now, extract ROI that encompasses both hands
        roi = hand_detector.extract_roi_from_hands(image_bgr, hand_results, padding=0.3)
        if roi is None:
            return "Unknown", 0.0, selected_language, hand_results
        
        # Use ROI for prediction (could be specialized two-hand model in future)
        prediction, confidence, detected_language = _predict_image_internal(roi, selected_language)
        
    else:
        logger.warning(f"Unexpected number of hands detected: {hand_results['hands_detected']}")
        return "Unknown", 0.0, selected_language, hand_results
    
    return prediction, confidence, detected_language, hand_results


def _predict_image_internal(image_bgr: np.ndarray, selected_language: str) -> Tuple[str, float, str]:
    """Internal prediction function without hand detection.
    
    Args:
        image_bgr: Input image in BGR format
        selected_language: Selected language for filtering ("ASL", "ISL", or "BSL")
        
    Returns:
        Tuple of (prediction, confidence, detected_language)
    """
    # Get correct model and metadata for selected language
    if selected_language not in models:
        logger.error(f"Model not available for language: {selected_language}")
        raise ValueError(f"Model not available for language: {selected_language}")
    
    language_model_info = models[selected_language]
    language_model = language_model_info["model"]
    language_img_size = language_model_info["img_size"]
    language_channels = language_model_info["channels"]
    language_class_names = language_model_info["class_names"]
    language_label_to_alphabet = language_model_info["label_to_alphabet"]
    
    # Preprocess the image
    try:
        x = _preprocess_roi(image_bgr, img_size=language_img_size, channels=language_channels)
        # Use model() directly for single prediction
        probs = language_model(x, training=False)[0].numpy()
        probs = np.array(probs, dtype=np.float32)
    except Exception as e:
        logger.error(f"Failed to preprocess or predict: {e}")
        raise ValueError(f"Failed to preprocess or predict: {e}")
    
    # Get prediction
    pred_idx = int(np.argmax(probs))
    pred_conf = float(probs[pred_idx])
    pred_full_label = language_class_names[pred_idx] if pred_idx < len(language_class_names) else ""
    
    logger.info(f"Model output: index={pred_idx}, label={pred_full_label}, confidence={pred_conf:.3f}")
    
    # Apply language filtering
    prediction, detected_language = _apply_language_filtering(
        pred_full_label, pred_conf, selected_language, language_label_to_alphabet
    )
    
    # Apply temporal smoothing
    stabilizer = stabilizers.get(selected_language)
    if stabilizer:
        stabilized_result = stabilizer.add_prediction(prediction, pred_conf, detected_language)
        
        # Return stable prediction if available, otherwise return filtered result
        if "stable" not in stabilized_result:
            return stabilized_result["prediction"], stabilized_result["confidence"], stabilized_result["language"]
        else:
            # Return filtered result for real-time feedback
            return prediction, pred_conf, detected_language
    
    return prediction, pred_conf, detected_language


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
    """Load models and metadata once at startup with validation."""
    global models, labels_meta, label_to_language, label_to_alphabet, class_names, img_size, channels
    
    try:
        # Force CPU-only execution
        try:
            tf.config.set_visible_devices([], "GPU")
        except Exception:
            pass  # Safe fallback
        
        logger.info("Starting model loading with validation...")
        
        # Initialize model dictionary
        models = {}
        
        # Supported languages and their model files
        supported_languages = {
            "ASL": "model.h5",
            "ISL": "model.h5", 
            "BSL": "model.h5"
        }
        
        # Load each model and its metadata
        for language, model_file in supported_languages.items():
            try:
                # Load metadata for this language
                labels_path = Path(__file__).parent.parent / "ml" / "models" / language.lower() / "labels.json"
                language_labels_meta = _load_metadata(labels_path)
                
                # Load model
                model_path = Path(__file__).parent.parent / "ml" / "models" / language.lower() / model_file
                language_model = tf.keras.models.load_model(str(model_path))
                
                # Validate model-label integrity
                model_output_shape = language_model.output_shape
                expected_classes = len(language_labels_meta["class_names"])
                
                if len(model_output_shape) > 1 and model_output_shape[-1] != expected_classes:
                    logger.error(f"Model output shape {model_output_shape} doesn't match number of classes {expected_classes}")
                    raise ValueError(f"Model-label mismatch for {language}: expected {expected_classes} classes, got {model_output_shape[-1]}")
                
                logger.info(f"✅ {language} model validation passed: {model_output_shape[-1]} classes")
                
                # Store model and metadata
                models[language] = {
                    "model": language_model,
                    "labels_meta": language_labels_meta,
                    "label_to_language": {label: language.upper() for label in language_labels_meta["class_names"]},
                    "label_to_alphabet": {label: label for label in language_labels_meta["class_names"]},
                    "class_names": language_labels_meta["class_names"],
                    "img_size": tuple(language_labels_meta.get("img_size", [96, 96])),
                    "channels": int(language_labels_meta.get("channels", 3))
                }
                
                logger.info(f"✅ {language} model loaded successfully: {model_path}")
                logger.info(f"✅ {language} classes loaded: {len(language_labels_meta['class_names'])}")
                
            except Exception as e:
                logger.error(f"❌ Failed to load {language} model: {e}")
                continue
        
        # Set defaults to ASL model for backward compatibility
        if "ASL" in models:
            model = models["ASL"]["model"]
            labels_meta = models["ASL"]["labels_meta"]
            label_to_language = models["ASL"]["label_to_language"]
            label_to_alphabet = models["ASL"]["label_to_alphabet"]
            class_names = models["ASL"]["class_names"]
            img_size = models["ASL"]["img_size"]
            channels = models["ASL"]["channels"]
        
        logger.info(f"✅ Total models loaded: {len(models)}")
        logger.info(f"✅ Languages supported: {list(models.keys())}")
        logger.info("🚀 Sign Language Recognition API is ready!")
        
    except Exception as e:
        logger.error(f"❌ Failed to load models: {e}")
        raise


@app.get("/")
async def root():
    """Root endpoint with API information."""
    # Calculate total classes across all models
    total_classes = sum(len(model_info["class_names"]) for model_info in models.values()) if models else 0
    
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
            "models_loaded": len(models) if models else 0,
            "total_classes": total_classes,
            "languages_supported": list(models.keys()) if models else [],
            "image_size": models["ASL"]["img_size"] if models and "ASL" in models else None,
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "models_loaded": len(models) if models else 0,
        "languages_supported": list(models.keys()) if models else [],
        "timestamp": datetime.now(timezone.utc).isoformat()
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict_base64(request: PredictionRequest):
    """
    Predict sign language from base64 encoded image with two-hand support.
    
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
        
        logger.info(f"Received prediction request for language: {request.selected_language}")
        
        # Decode image
        image_bgr = _decode_base64_image(request.image_base64)
        
        # Run prediction with hand detection
        prediction, confidence, detected_language, hand_info = _predict_image_with_hands(
            image_bgr, request.selected_language.upper()
        )
        
        # Use hand status for better user feedback
        final_prediction = prediction
        if hand_info['status'] in ['No Hand', 'Detection Error']:
            final_prediction = hand_info['status']
        
        logger.info(f"Final prediction: {final_prediction} (confidence: {confidence:.3f})")
        
        return PredictionResponse(
            prediction=final_prediction,
            confidence=confidence,
            language=detected_language or request.selected_language,
            timestamp=datetime.now(timezone.utc).isoformat()
        )
        
    except ValueError as e:
        logger.error(f"Value error in prediction: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Unexpected error in prediction: {e}")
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
    Predict sign language from uploaded image file with two-hand support.
    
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
        
        logger.info(f"Received file prediction request for language: {selected_language}")
        
        # Decode image
        image_bgr = _decode_upload_file(image_file)
        
        # Run prediction with hand detection
        prediction, confidence, detected_language, hand_info = _predict_image_with_hands(
            image_bgr, selected_language.upper()
        )
        
        # Use hand status for better user feedback
        final_prediction = prediction
        if hand_info['status'] in ['No Hand', 'Detection Error']:
            final_prediction = hand_info['status']
        
        logger.info(f"Final file prediction: {final_prediction} (confidence: {confidence:.3f})")
        
        return PredictionResponse(
            prediction=final_prediction,
            confidence=confidence,
            language=detected_language or selected_language,
            timestamp=datetime.now(timezone.utc).isoformat()
        )
        
    except ValueError as e:
        logger.error(f"Value error in file prediction: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Unexpected error in file prediction: {e}")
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
