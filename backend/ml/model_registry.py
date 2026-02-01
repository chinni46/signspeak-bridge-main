"""Model Registry for Multi-Language Sign Language Recognition.

This module provides a centralized, thread-safe registry for managing
multiple sign language models with lazy loading and caching capabilities.

Design Principles:
- Lazy loading: Models are loaded only on first use
- Memory efficient: Each model loaded once and cached
- Thread-safe: Safe for concurrent API requests
- Extensible: Easy to add new languages
- Production-ready: Proper error handling and validation

Example Usage:
    registry = ModelRegistry()
    model, metadata = registry.get_model("ASL")
    prediction = model.predict(preprocessed_input)
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import tensorflow as tf


class ModelMetadata:
    """Container for model metadata and configuration."""
    
    def __init__(self, labels_path: Path):
        """Initialize metadata from labels.json file.
        
        Args:
            labels_path: Path to the labels.json file
            
        Raises:
            FileNotFoundError: If labels.json doesn't exist
            ValueError: If labels.json is malformed
        """
        if not labels_path.exists():
            raise FileNotFoundError(
                f"labels.json not found at {labels_path.resolve()}. "
                f"Train the model first."
            )
        
        with labels_path.open("r", encoding="utf-8") as f:
            self._data = json.load(f)
        
        # Validate required fields
        required_fields = ["language", "class_names", "num_classes", "img_size", "channels"]
        for field in required_fields:
            if field not in self._data:
                raise ValueError(f"Missing required field '{field}' in labels.json")
        
        self.language: str = self._data["language"]
        self.class_names: List[str] = self._data["class_names"]
        self.num_classes: int = self._data["num_classes"]
        self.img_size: Tuple[int, int] = tuple(self._data["img_size"])
        self.channels: int = self._data["channels"]
        
        # Optional mappings for backward compatibility
        self.label_to_language: Dict[str, str] = self._data.get("label_to_language", {})
        self.label_to_alphabet: Dict[str, str] = self._data.get("label_to_alphabet", {})
    
    @property
    def data(self) -> Dict:
        """Access to raw metadata dictionary."""
        return self._data


class ModelRegistry:
    """Thread-safe registry for managing multiple sign language models.
    
    Maintains a mapping of language codes to (model, metadata) pairs
    with lazy loading and in-memory caching.
    """
    
    # Supported languages and their model paths
    SUPPORTED_LANGUAGES = {
        "ASL": "models/asl",
        "ISL": "models/isl", 
        "BSL": "models/bsl"
    }
    
    def __init__(self, models_dir: Optional[Union[str, Path]] = None):
        """Initialize the model registry.
        
        Args:
            models_dir: Base directory containing model subdirectories.
                       Defaults to current working directory.
        """
        self.models_dir = Path(models_dir) if models_dir else Path.cwd()
        self._cache: Dict[str, Tuple[tf.keras.Model, ModelMetadata]] = {}
        self._lock = threading.RLock()  # Reentrant lock for thread safety
        
        # Validate that all supported languages have required files
        self._validate_model_structure()
    
    def _validate_model_structure(self) -> None:
        """Validate that all supported languages have required model files."""
        for language, model_dir in self.SUPPORTED_LANGUAGES.items():
            full_model_dir = self.models_dir / model_dir
            model_path = full_model_dir / "model.h5"
            labels_path = full_model_dir / "labels.json"
            
            if not full_model_dir.exists():
                raise FileNotFoundError(
                    f"Model directory not found: {full_model_dir.resolve()}"
                )
            if not model_path.exists():
                raise FileNotFoundError(
                    f"Model file not found: {model_path.resolve()}"
                )
            if not labels_path.exists():
                raise FileNotFoundError(
                    f"Labels file not found: {labels_path.resolve()}"
                )
    
    def get_available_languages(self) -> List[str]:
        """Get list of available language codes.
        
        Returns:
            List of supported language codes (e.g., ["ASL", "ISL", "BSL"])
        """
        return list(self.SUPPORTED_LANGUAGES.keys())
    
    def is_language_supported(self, language: str) -> bool:
        """Check if a language is supported.
        
        Args:
            language: Language code to check (case-insensitive)
            
        Returns:
            True if language is supported, False otherwise
        """
        return language.upper() in self.SUPPORTED_LANGUAGES
    
    def _load_model_and_metadata(self, language: str) -> Tuple[tf.keras.Model, ModelMetadata]:
        """Load model and metadata for a specific language.
        
        This method performs the actual file loading and should only be called
        within a locked context.
        
        Args:
            language: Language code (case-insensitive)
            
        Returns:
            Tuple of (loaded_model, metadata)
            
        Raises:
            ValueError: If language is not supported
            FileNotFoundError: If model files are missing
        """
        language = language.upper()
        if not self.is_language_supported(language):
            raise ValueError(f"Unsupported language: {language}. "
                           f"Supported: {self.get_available_languages()}")
        
        model_dir = self.models_dir / self.SUPPORTED_LANGUAGES[language]
        model_path = model_dir / "model.h5"
        labels_path = model_dir / "labels.json"
        
        # Load metadata first (validates the labels file)
        metadata = ModelMetadata(labels_path)
        
        # Verify language consistency
        if metadata.language.lower() != language.lower():
            raise ValueError(
                f"Language mismatch: expected {language}, "
                f"found {metadata.language} in {labels_path}"
            )
        
        # Load the Keras model
        model = tf.keras.models.load_model(str(model_path))
        
        return model, metadata
    
    def get_model(self, language: str) -> Tuple[tf.keras.Model, ModelMetadata]:
        """Get model and metadata for a specific language.
        
        Implements lazy loading - models are loaded on first access
        and cached for subsequent requests.
        
        Args:
            language: Language code (case-insensitive, e.g., "ASL", "isl")
            
        Returns:
            Tuple of (loaded_model, metadata)
            
        Raises:
            ValueError: If language is not supported
            FileNotFoundError: If model files are missing
        """
        language = language.upper()
        
        # Check cache first (fast path)
        with self._lock:
            if language in self._cache:
                return self._cache[language]
            
            # Load model if not in cache (slow path, still under lock)
            model, metadata = self._load_model_and_metadata(language)
            self._cache[language] = (model, metadata)
            
            return model, metadata
    
    def preload_models(self, languages: Optional[List[str]] = None) -> None:
        """Preload models into cache to reduce first-request latency.
        
        Args:
            languages: List of language codes to preload. If None,
                      loads all supported languages.
        """
        if languages is None:
            languages = self.get_available_languages()
        
        for language in languages:
            try:
                self.get_model(language)
                print(f"Preloaded model for language: {language}")
            except Exception as e:
                print(f"Failed to preload model for {language}: {e}")
    
    def clear_cache(self, language: Optional[str] = None) -> None:
        """Clear cached models from memory.
        
        Args:
            language: Specific language to clear. If None, clears all.
        """
        with self._lock:
            if language:
                language = language.upper()
                if language in self._cache:
                    del self._cache[language]
            else:
                self._cache.clear()
    
    def get_cache_info(self) -> Dict[str, Dict]:
        """Get information about cached models.
        
        Returns:
            Dictionary with cache statistics for monitoring/debugging
        """
        with self._lock:
            return {
                lang: {
                    "cached": True,
                    "model_path": str(self.models_dir / self.SUPPORTED_LANGUAGES[lang] / "model.h5"),
                    "labels_path": str(self.models_dir / self.SUPPORTED_LANGUAGES[lang] / "labels.json"),
                    "num_classes": metadata.num_classes,
                    "img_size": metadata.img_size
                }
                for lang, (_, metadata) in self._cache.items()
            }


# Global registry instance for application-wide use
_global_registry: Optional[ModelRegistry] = None
_registry_lock = threading.Lock()


def get_global_registry(models_dir: Optional[Union[str, Path]] = None) -> ModelRegistry:
    """Get or create the global model registry instance.
    
    Provides a singleton pattern for application-wide model access.
    
    Args:
        models_dir: Base directory for models (only used on first call)
        
    Returns:
        The global ModelRegistry instance
    """
    global _global_registry
    
    if _global_registry is None:
        with _registry_lock:
            if _global_registry is None:  # Double-check pattern
                _global_registry = ModelRegistry(models_dir)
    
    return _global_registry


def reset_global_registry() -> None:
    """Reset the global registry instance.
    
    Useful for testing or when model directory changes.
    """
    global _global_registry
    
    with _registry_lock:
        _global_registry = None
