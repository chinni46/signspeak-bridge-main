"""Test script for FastAPI integration with multi-language support.

This script tests the core functionality of the updated inference pipeline
to ensure proper language-based model loading and predictions.

Usage:
    python test_api_integration.py
"""

import sys
import logging
from pathlib import Path
import numpy as np

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_registry_initialization():
    """Test ModelRegistry initialization and language discovery."""
    print("\n=== Testing ModelRegistry Initialization ===")
    
    try:
        from model_registry import get_global_registry
        
        registry = get_global_registry()
        available_languages = registry.get_available_languages()
        
        print(f"✅ Registry initialized successfully")
        print(f"✅ Available languages: {available_languages}")
        
        # Test language validation
        assert "ASL" in available_languages, "ASL should be available"
        assert registry.is_language_supported("ASL"), "ASL should be supported"
        assert not registry.is_language_supported("INVALID"), "Invalid language should not be supported"
        
        print("✅ Language validation working correctly")
        return True
        
    except Exception as e:
        print(f"❌ Registry initialization failed: {e}")
        return False


def test_model_loading():
    """Test model loading for each available language."""
    print("\n=== Testing Model Loading ===")
    
    try:
        from model_registry import get_global_registry
        
        registry = get_global_registry()
        available_languages = registry.get_available_languages()
        
        for language in available_languages:
            print(f"Testing {language} model loading...")
            
            model, metadata = registry.get_model(language)
            
            # Verify model structure
            assert hasattr(model, 'predict'), f"{language} model should have predict method"
            
            # Verify metadata
            assert hasattr(metadata, 'class_names'), f"{language} metadata should have class_names"
            assert hasattr(metadata, 'img_size'), f"{language} metadata should have img_size"
            assert hasattr(metadata, 'channels'), f"{language} metadata should have channels"
            
            print(f"  ✅ {language}: {metadata.num_classes} classes, size {metadata.img_size}")
        
        print("✅ All models loaded successfully")
        return True
        
    except Exception as e:
        print(f"❌ Model loading failed: {e}")
        return False


def test_predictor_initialization():
    """Test SignLanguagePredictor initialization."""
    print("\n=== Testing Predictor Initialization ===")
    
    try:
        from predict import get_predictor
        
        predictor = get_predictor()
        available_languages = predictor.get_available_languages()
        
        print(f"✅ Predictor initialized successfully")
        print(f"✅ Available languages: {available_languages}")
        
        # Test model info retrieval
        for language in available_languages:
            info = predictor.get_model_info(language)
            expected_keys = ["language", "num_classes", "img_size", "channels", "class_names"]
            
            for key in expected_keys:
                assert key in info, f"{language} info should have {key}"
            
            print(f"  ✅ {language} info retrieved: {info['num_classes']} classes")
        
        return True
        
    except Exception as e:
        print(f"❌ Predictor initialization failed: {e}")
        return False


def test_prediction_pipeline():
    """Test the prediction pipeline with dummy data."""
    print("\n=== Testing Prediction Pipeline ===")
    
    try:
        from predict import get_predictor
        
        predictor = get_predictor()
        available_languages = predictor.get_available_languages()
        
        # Create dummy ROI data (96x96 BGR image)
        dummy_roi = np.random.randint(0, 255, (96, 96, 3), dtype=np.uint8)
        
        for language in available_languages:
            print(f"Testing {language} prediction pipeline...")
            
            # Test prediction with dummy data
            result = predictor.predict_from_roi(
                roi_bgr=dummy_roi,
                selected_language=language,
                confidence_threshold=0.1  # Low threshold for testing
            )
            
            # Verify result structure
            expected_keys = ["prediction", "confidence", "language"]
            for key in expected_keys:
                assert key in result, f"Result should have {key}"
            
            assert result["language"] == language.upper(), f"Language should match"
            assert isinstance(result["confidence"], float), f"Confidence should be float"
            assert result["prediction"] in ["Unknown"] + [chr(i) for i in range(ord('A'), ord('Z') + 1)], \
                f"Prediction should be alphabet or Unknown"
            
            print(f"  ✅ {language}: {result['prediction']} ({result['confidence']:.3f})")
        
        print("✅ Prediction pipeline working correctly")
        return True
        
    except Exception as e:
        print(f"❌ Prediction pipeline failed: {e}")
        return False


def test_convenience_functions():
    """Test convenience functions for direct usage."""
    print("\n=== Testing Convenience Functions ===")
    
    try:
        from predict import predict_sign, get_supported_languages
        
        # Test get_supported_languages
        languages = get_supported_languages()
        assert isinstance(languages, list), "Should return list"
        assert len(languages) > 0, "Should have at least one language"
        
        # Test predict_sign function
        dummy_roi = np.random.randint(0, 255, (96, 96, 3), dtype=np.uint8)
        result = predict_sign(
            roi_bgr=dummy_roi,
            selected_language=languages[0],
            confidence_threshold=0.1
        )
        
        expected_keys = ["prediction", "confidence", "language"]
        for key in expected_keys:
            assert key in result, f"Result should have {key}"
        
        print("✅ Convenience functions working correctly")
        return True
        
    except Exception as e:
        print(f"❌ Convenience functions failed: {e}")
        return False


def test_error_handling():
    """Test error handling for invalid inputs."""
    print("\n=== Testing Error Handling ===")
    
    try:
        from predict import get_predictor
        
        predictor = get_predictor()
        
        # Test invalid language
        try:
            predictor.predict_from_roi(
                roi_bgr=np.zeros((96, 96, 3), dtype=np.uint8),
                selected_language="INVALID",
                confidence_threshold=0.75
            )
            print("❌ Should have raised ValueError for invalid language")
            return False
        except ValueError:
            print("✅ Correctly rejected invalid language")
        
        # Test invalid ROI
        try:
            predictor.predict_from_roi(
                roi_bgr=np.array([]),  # Empty array
                selected_language="ASL",
                confidence_threshold=0.75
            )
            print("❌ Should have raised ValueError for empty ROI")
            return False
        except ValueError:
            print("✅ Correctly rejected empty ROI")
        
        # Test invalid confidence threshold
        try:
            predictor.predict_from_roi(
                roi_bgr=np.zeros((96, 96, 3), dtype=np.uint8),
                selected_language="ASL",
                confidence_threshold=1.5  # Invalid threshold
            )
            print("❌ Should have raised ValueError for invalid confidence")
            return False
        except ValueError:
            print("✅ Correctly rejected invalid confidence threshold")
        
        print("✅ Error handling working correctly")
        return True
        
    except Exception as e:
        print(f"❌ Error handling test failed: {e}")
        return False


def main():
    """Run all integration tests."""
    print("🚀 Starting FastAPI Integration Tests")
    print("=" * 50)
    
    tests = [
        test_registry_initialization,
        test_model_loading,
        test_predictor_initialization,
        test_prediction_pipeline,
        test_convenience_functions,
        test_error_handling
    ]
    
    passed = 0
    total = len(tests)
    
    for test_func in tests:
        try:
            if test_func():
                passed += 1
        except Exception as e:
            print(f"❌ Test {test_func.__name__} crashed: {e}")
    
    print("\n" + "=" * 50)
    print(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! FastAPI integration is ready.")
        return 0
    else:
        print("⚠️  Some tests failed. Check the errors above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
