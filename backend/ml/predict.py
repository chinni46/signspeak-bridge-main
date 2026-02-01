"""FastAPI Integration for Multi-Language Sign Language Recognition.

This module provides the core inference functions for FastAPI endpoints,
supporting dynamic language-based model selection through the ModelRegistry.

Key Features:
- Dynamic model loading based on selected language
- Thread-safe inference for concurrent API requests
- Alphabet-only predictions (A-Z) with confidence scoring
- Configurable confidence thresholding
- Clean separation from real-time webcam functionality

API Integration:
    Used by FastAPI endpoints:
    - POST /predict (JSON with image data)
    - POST /predict/file (multipart file upload)

Request Format:
    {
        "selected_language": "ASL" | "ISL" | "BSL",
        "confidence_threshold": 0.75  # optional
    }

Response Format:
    {
        "prediction": "A",  # alphabet letter or "Unknown"
        "confidence": 0.92,
        "language": "ASL"
    }
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import tensorflow as tf

from model_registry import get_global_registry, ModelRegistry
from api_utils import _preprocess_roi

# Import language-specific policies
try:
    from realtime_predict import LanguagePolicy
except ImportError:
    # Fallback if realtime_predict not available
    class LanguagePolicy:
        POLICIES = {
            "ASL": {"min_confidence": 0.70, "max_confidence": 0.75},
            "ISL": {"min_confidence": 0.80, "max_confidence": 0.85},
            "BSL": {"min_confidence": 0.80, "max_confidence": 0.85}
        }
        
        @classmethod
        def get_confidence_threshold(cls, language: str) -> float:
            language = language.upper()
            if language not in cls.POLICIES:
                return 0.75  # Default fallback
            policy = cls.POLICIES[language]
            return (policy["min_confidence"] + policy["max_confidence"]) / 2

# Configure logging
logger = logging.getLogger(__name__)


class SignLanguagePredictor:
    """High-level predictor for multi-language sign recognition.
    
    Provides a clean interface for FastAPI endpoints with automatic
    model selection, preprocessing, and post-processing.
    """
    
    def __init__(self, models_dir: Optional[Union[str, Path]] = None):
        """Initialize the predictor.
        
        Args:
            models_dir: Base directory containing model subdirectories.
                       If None, uses current working directory.
        """
        self.registry = get_global_registry(models_dir)
        self._validate_setup()
    
    def _validate_setup(self) -> None:
        """Validate that the registry is properly configured."""
        available_languages = self.registry.get_available_languages()
        if not available_languages:
            raise RuntimeError("No sign language models found in registry")
        
        logger.info(f"Initialized predictor with languages: {available_languages}")
    
    def predict_from_roi(
        self,
        roi_bgr: np.ndarray,
        selected_language: str,
        confidence_threshold: Optional[float] = None
    ) -> Dict[str, Union[str, float]]:
        """Make prediction from a Region of Interest (ROI) image.
        
        Args:
            roi_bgr: Input image in BGR format (numpy array)
            selected_language: Target language code ("ASL", "ISL", "BSL")
            confidence_threshold: Minimum confidence for valid predictions.
                              If None, uses language-specific recommended threshold.
            
        Returns:
            Dictionary with prediction results:
            {
                "prediction": "A" | "B" | ... | "Unknown",
                "confidence": 0.0-1.0,
                "language": "ASL"
            }
            
        Raises:
            ValueError: If language is not supported
            RuntimeError: If model loading fails
        """
        # Validate inputs
        if not isinstance(roi_bgr, np.ndarray) or roi_bgr.size == 0:
            raise ValueError("Invalid ROI: must be non-empty numpy array")
        
        if not self.registry.is_language_supported(selected_language):
            raise ValueError(
                f"Unsupported language: {selected_language}. "
                f"Supported: {self.registry.get_available_languages()}"
            )
        
        # Use language-specific confidence threshold if not provided
        if confidence_threshold is None:
            confidence_threshold = LanguagePolicy.get_confidence_threshold(selected_language)
        
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0.0 and 1.0")
        
        try:
            # Get model and metadata (lazy loaded and cached)
            model, metadata = self.registry.get_model(selected_language)
            
            # Preprocess ROI
            processed_input = _preprocess_roi(
                roi_bgr=roi_bgr,
                img_size=metadata.img_size,
                channels=metadata.channels
            )
            
            # Make prediction
            prediction_probs = model(processed_input, training=False)[0].numpy()
            prediction_probs = np.array(prediction_probs, dtype=np.float32)
            
            # Get top prediction
            predicted_idx = int(np.argmax(prediction_probs))
            confidence = float(prediction_probs[predicted_idx])
            predicted_label = metadata.class_names[predicted_idx] if predicted_idx < len(metadata.class_names) else ""
            
            # Post-process: filter to alphabet-only predictions
            final_prediction = self._postprocess_prediction(
                predicted_label=predicted_label,
                confidence=confidence,
                confidence_threshold=confidence_threshold
            )
            
            return {
                "prediction": final_prediction,
                "confidence": confidence,
                "language": selected_language.upper()
            }
            
        except Exception as e:
            logger.error(f"Prediction failed for language {selected_language}: {e}")
            raise RuntimeError(f"Prediction failed: {e}") from e
    
    def _postprocess_prediction(
        self,
        predicted_label: str,
        confidence: float,
        confidence_threshold: float
    ) -> str:
        """Post-process model output to alphabet-only predictions.
        
        Args:
            predicted_label: Raw model output label
            confidence: Prediction confidence score
            confidence_threshold: Minimum confidence for acceptance
            
        Returns:
            Alphabet letter (A-Z) or "Unknown"
        """
        # Apply confidence threshold
        if confidence < confidence_threshold:
            return "Unknown"
        
        # Filter to alphabet-only predictions (A-Z)
        if not predicted_label or len(predicted_label) != 1:
            return "Unknown"
        
        predicted_letter = predicted_label.upper()
        if 'A' <= predicted_letter <= 'Z':
            return predicted_letter
        
        return "Unknown"
    
    def get_model_info(self, language: str) -> Dict[str, Union[str, int, Tuple[int, int]]]:
        """Get information about a specific language model.
        
        Args:
            language: Language code to query
            
        Returns:
            Dictionary with model metadata
            
        Raises:
            ValueError: If language is not supported
        """
        if not self.registry.is_language_supported(language):
            raise ValueError(
                f"Unsupported language: {language}. "
                f"Supported: {self.registry.get_available_languages()}"
            )
        
        _, metadata = self.registry.get_model(language)
        
        return {
            "language": metadata.language,
            "num_classes": metadata.num_classes,
            "img_size": metadata.img_size,
            "channels": metadata.channels,
            "class_names": metadata.class_names
        }
    
    def get_available_languages(self) -> list[str]:
        """Get list of available language codes.
        
        Returns:
            List of supported language codes
        """
        return self.registry.get_available_languages()
    
    def preload_models(self, languages: Optional[list[str]] = None) -> None:
        """Preload models to reduce first-request latency.
        
        Args:
            languages: Languages to preload. If None, loads all.
        """
        self.registry.preload_models(languages)
    
    def get_cache_status(self) -> Dict[str, Dict]:
        """Get cache status for monitoring.
        
        Returns:
            Dictionary with cache information
        """
        return self.registry.get_cache_info()


# Global predictor instance for FastAPI application
_global_predictor: Optional[SignLanguagePredictor] = None
_predictor_lock = threading.Lock()


def get_predictor(models_dir: Optional[Union[str, Path]] = None) -> SignLanguagePredictor:
    """Get or create the global predictor instance.
    
    Provides singleton pattern for FastAPI application.
    
    Args:
        models_dir: Base directory for models (only used on first call)
        
    Returns:
        The global SignLanguagePredictor instance
    """
    global _global_predictor
    
    if _global_predictor is None:
        with _predictor_lock:
            if _global_predictor is None:  # Double-check pattern
                _global_predictor = SignLanguagePredictor(models_dir)
    
    return _global_predictor


def reset_predictor() -> None:
    """Reset the global predictor instance.
    
    Useful for testing or configuration changes.
    """
    global _global_predictor
    
    with _predictor_lock:
        _global_predictor = None


# Convenience functions for direct usage
def predict_sign(
    roi_bgr: np.ndarray,
    selected_language: str,
    confidence_threshold: Optional[float] = None,
    models_dir: Optional[Union[str, Path]] = None
) -> Dict[str, Union[str, float]]:
    """Convenience function for single predictions.
    
    Args:
        roi_bgr: Input image in BGR format
        selected_language: Target language code
        confidence_threshold: Minimum confidence for valid predictions.
                          If None, uses language-specific recommended threshold.
        models_dir: Models directory (only used on first call)
        
    Returns:
        Prediction result dictionary
    """
    predictor = get_predictor(models_dir)
    return predictor.predict_from_roi(roi_bgr, selected_language, confidence_threshold)


def get_supported_languages(models_dir: Optional[Union[str, Path]] = None) -> list[str]:
    """Get list of supported languages.
    
    Args:
        models_dir: Models directory (only used on first call)
        
    Returns:
        List of supported language codes
    """
    predictor = get_predictor(models_dir)
    return predictor.get_available_languages()
