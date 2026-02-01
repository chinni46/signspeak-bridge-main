"""realtime_predict.py

Real-time webcam-based single-hand sign recognition with language-aware filtering and optional TTS.

Key behavior:
- Loads saved_model/asl_model.h5 once.
- Loads saved_model/labels.json once (expects language-prefixed class names like ASL_A, ISL_B).
- Captures webcam frames continuously using OpenCV.
- Detects a single hand bounding box (MediaPipe Hands if available; otherwise falls back to full frame).
- Preprocesses ROI exactly as in training:
  - Resize to labels.json["img_size"]
  - Convert to RGB
  - Normalize to [0, 1]
- Predicts label + confidence per frame.
- Applies temporal smoothing (moving average over probabilities).
- Applies confidence threshold and language filtering:
  - If confidence < threshold -> "Unknown"
  - If predicted label language != selected_language -> "Unknown"
  - Else -> output alphabet only (A, B, C, ...)
- Optional text-to-speech (TTS) for valid alphabet predictions using pyttsx3:
  - Speaks only when prediction is stable for several frames
  - Never speaks "Unknown" predictions
  - Non-blocking to avoid video lag

Run:
    python realtime_predict.py --selected_language ASL
    python realtime_predict.py --selected_language ASL --enable_tts

Exit:
- Press 'q' to quit.
"""

from __future__ import annotations

import argparse
import json
import time
import atexit
import signal
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

try:
    import cv2  # type: ignore
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "OpenCV is required for realtime prediction. Install with: pip install opencv-python"
    ) from e

import tensorflow as tf

from model_registry import get_global_registry

try:
    import pyttsx3  # type: ignore
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "pyttsx3 is required for text-to-speech. Install with: pip install pyttsx3"
    ) from e

import sys


def _try_disable_gpu() -> None:
    """Force CPU-only execution if a GPU is visible."""

    try:
        tf.config.set_visible_devices([], "GPU")
    except Exception:
        # Safe fallback: if TF is already initialized or no GPU exists.
        pass


def _parse_language_and_alphabet(full_label: str) -> Tuple[str, str]:
    parts = full_label.split("_", maxsplit=1)
    if len(parts) != 2:
        return "", ""
    return parts[0].strip().upper(), parts[1].strip().upper()


def _load_metadata(labels_path: Path) -> Dict:
    if not labels_path.exists():
        raise FileNotFoundError(
            f"labels.json not found at {labels_path.resolve()}. Train the model first."
        )
    with labels_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _preprocess_roi(
    roi_bgr: np.ndarray,
    img_size: Tuple[int, int],
    channels: int,
) -> tf.Tensor:
    """Convert BGR ROI -> RGB float32 batch in [0,1] with expected size."""

    if channels != 3:
        raise ValueError("This realtime pipeline currently expects channels=3.")

    roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
    roi_rgb = cv2.resize(roi_rgb, (img_size[1], img_size[0]), interpolation=cv2.INTER_LINEAR)
    x = roi_rgb.astype(np.float32) / 255.0
    x = np.expand_dims(x, axis=0)
    # Convert to TensorFlow tensor to match training format
    x = tf.convert_to_tensor(x, dtype=tf.float32)
    return x


class HandDetector:
    """Multi-hand detection system for real-time sign language recognition.

    Phase 3 Enhancement:
    - Detects up to 2 hands using MediaPipe Hands
    - Returns landmark data for language-aware ROI processing
    - Provides structured hand detection results for inference gating

    MediaPipe Configuration:
    - max_num_hands=2 (supports two-handed sign languages)
    - model_complexity=1 (balanced accuracy/performance)
    - min_detection_confidence=0.6 (reliable detection)
    - min_tracking_confidence=0.6 (stable tracking)
    """

    def __init__(self) -> None:
        self._mode = "fallback"
        self._mp_hands = None
        self._hands = None

        try:
            import mediapipe as mp  # type: ignore
            print("MediaPipe imported successfully")

            # Try to access solutions with fallback
            try:
                self._mp_hands = mp.solutions.hands
                self._hands = self._mp_hands.Hands(
                    static_image_mode=False,
                    max_num_hands=2,
                    model_complexity=0,  # Lower complexity for better detection
                    min_detection_confidence=0.3,  # Much lower threshold
                    min_tracking_confidence=0.3,  # Much lower threshold
                )
                self._mode = "mediapipe"
                print("MediaPipe Hands initialized successfully")
            except AttributeError as e:
                print(f"MediaPipe solutions not available: {e}")
                # Try alternative approach
                try:
                    self._mp_hands = mp.hands
                    self._hands = self._mp_hands.Hands(
                        static_image_mode=False,
                        max_num_hands=2,
                        model_complexity=0,
                        min_detection_confidence=0.3,
                        min_tracking_confidence=0.3,
                    )
                    self._mode = "mediapipe"
                    print("MediaPipe Hands initialized successfully (alternative)")
                except Exception as e2:
                    print(f"MediaPipe initialization failed: {e2}")
        except Exception as e:
            print(f"MediaPipe import failed: {e}")
            self._mode = "fallback"

    def detect_hands(self, frame_bgr: np.ndarray) -> Tuple[List[np.ndarray], str]:
        """Detect hands and return landmark data.
        
        Args:
            frame_bgr: Input BGR frame
            
        Returns:
            Tuple[List[np.ndarray], str]: 
                - List of landmark arrays (one per detected hand)
                - Detection mode ("mediapipe" or "fallback")
        """
        
        h, w = frame_bgr.shape[:2]
        
        if self._mode == "mediapipe" and self._hands is not None:
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            res = self._hands.process(frame_rgb)
            
            if res.multi_hand_landmarks:
                hand_landmarks = []
                for hand_landmark in res.multi_hand_landmarks:
                    # Convert normalized landmarks to pixel coordinates
                    landmarks = np.array([[lm.x * w, lm.y * h] for lm in hand_landmark.landmark])
                    hand_landmarks.append(landmarks)
                
                return hand_landmarks, "mediapipe"
        
        # Fallback: return empty list (no hands detected)
        return [], "fallback"

    def get_fallback_roi(self, frame_bgr: np.ndarray) -> Tuple[int, int, int, int]:
        """Legacy fallback ROI for compatibility (centered square)."""
        h, w = frame_bgr.shape[:2]
        side = int(min(w, h) * 0.6)
        cx, cy = w // 2, h // 2
        x1 = max(cx - side // 2, 0)
        y1 = max(cy - side // 2, 0)
        x2 = min(cx + side // 2, w - 1)
        y2 = min(cy + side // 2, h - 1)
        return x1, y1, x2, y2

    def detect(self, frame_bgr: np.ndarray) -> Tuple[int, int, int, int]:
        """Legacy method for backward compatibility."""
        return self.get_fallback_roi(frame_bgr)


def _smooth_probs(probs_window: Deque[np.ndarray]) -> np.ndarray:
    stacked = np.stack(list(probs_window), axis=0)
    return np.mean(stacked, axis=0)


class ROIAggregator:
    """Language-aware ROI extraction for Phase 3 robust perception.
    
    Handles different ROI strategies based on sign language requirements:
    - ASL: 1 hand required (strongest confidence hand)
    - ISL: 2 hands required (bounding box covering both)
    - BSL: 2 hands required (bounding box covering both)
    
    Ensures CNNs only see valid hand regions, never background-only frames.
    """
    
    def __init__(self, padding: int = 20):
        """Initialize ROI aggregator with padding parameter.
        
        Args:
            padding: Pixel padding around detected hands (default: 20px)
        """
        self.padding = padding
    
    def extract_roi(self, 
                    frame_bgr: np.ndarray, 
                    hand_landmarks: List[np.ndarray], 
                    language: str) -> Tuple[Optional[np.ndarray], str]:
        """Extract ROI based on language requirements and hand detection.
        
        Args:
            frame_bgr: Input BGR frame
            hand_landmarks: List of landmark arrays from HandDetector
            language: Target sign language (ASL, ISL, BSL)
            
        Returns:
            Tuple[Optional[np.ndarray], str]:
                - ROI image if valid, None if requirements not met
                - Status message for user feedback
        """
        h, w = frame_bgr.shape[:2]
        
        # Get language policy
        try:
            policy = LanguagePolicy.get_policy(language)
            required_hands = policy["required_hands"]
        except ValueError:
            # Fallback for unknown languages
            required_hands = 1
        
        # Determine missing hand message
        if language == "ASL":
            missing_msg = "No Hand"
        elif language in ["ISL", "BSL"]:
            missing_msg = "Show Both Hands"
        else:
            missing_msg = "No Hand"
        
        # Check if required number of hands detected
        detected_hands = len(hand_landmarks)
        if detected_hands < required_hands:
            return None, missing_msg
        
        # Extract ROI based on language strategy
        if language == "ASL":
            # ASL: Use strongest single hand
            roi = self._extract_single_hand_roi(frame_bgr, hand_landmarks, w, h)
        else:
            # ISL/BSL: Use bounding box covering both hands
            roi = self._extract_dual_hand_roi(frame_bgr, hand_landmarks, w, h)
        
        if roi is None:
            return None, missing_msg
        
        return roi, "OK"
    
    def _extract_single_hand_roi(self, 
                                frame_bgr: np.ndarray, 
                                hand_landmarks: List[np.ndarray], 
                                frame_w: int, 
                                frame_h: int) -> Optional[np.ndarray]:
        """Extract ROI for single-hand sign languages (ASL)."""
        if not hand_landmarks:
            return None
        
        # Use first detected hand (MediaPipe already sorts by confidence)
        landmarks = hand_landmarks[0]
        
        # Get bounding box with padding
        x_coords = landmarks[:, 0]
        y_coords = landmarks[:, 1]
        
        x1 = max(int(np.min(x_coords)) - self.padding, 0)
        y1 = max(int(np.min(y_coords)) - self.padding, 0)
        x2 = min(int(np.max(x_coords)) + self.padding, frame_w - 1)
        y2 = min(int(np.max(y_coords)) + self.padding, frame_h - 1)
        
        # Ensure valid ROI dimensions
        if x2 <= x1 or y2 <= y1:
            return None
        
        return frame_bgr[y1:y2, x1:x2]
    
    def _extract_dual_hand_roi(self, 
                              frame_bgr: np.ndarray, 
                              hand_landmarks: List[np.ndarray], 
                              frame_w: int, 
                              frame_h: int) -> Optional[np.ndarray]:
        """Extract ROI covering both hands for two-handed sign languages."""
        if len(hand_landmarks) < 2:
            return None
        
        # Combine landmarks from both hands
        all_landmarks = np.vstack(hand_landmarks)
        
        # Get bounding box covering both hands with padding
        x_coords = all_landmarks[:, 0]
        y_coords = all_landmarks[:, 1]
        
        x1 = max(int(np.min(x_coords)) - self.padding, 0)
        y1 = max(int(np.min(y_coords)) - self.padding, 0)
        x2 = min(int(np.max(x_coords)) + self.padding, frame_w - 1)
        y2 = min(int(np.max(y_coords)) + self.padding, frame_h - 1)
        
        # Ensure valid ROI dimensions
        if x2 <= x1 or y2 <= y1:
            return None
        
        return frame_bgr[y1:y2, x1:x2]


class LanguagePolicy:
    """Language-specific runtime policies for production-grade sign recognition.
    
    Enforces strict per-language rules:
    - ASL: ≥1 hand, 0.70-0.75 confidence, medium smoothing (5 frames)
    - ISL: =2 hands, 0.80-0.85 confidence, low smoothing (2-3 frames)
    - BSL: =2 hands, 0.80-0.85 confidence, low smoothing (2-3 frames)
    """
    
    POLICIES = {
        "ASL": {
            "required_hands": 1,
            "min_confidence": 0.70,
            "max_confidence": 0.75,
            "smoothing_frames": 5,
            "stability_frames": 3
        },
        "ISL": {
            "required_hands": 2,
            "min_confidence": 0.80,
            "max_confidence": 0.85,
            "smoothing_frames": 3,
            "stability_frames": 2
        },
        "BSL": {
            "required_hands": 2,
            "min_confidence": 0.80,
            "max_confidence": 0.85,
            "smoothing_frames": 3,
            "stability_frames": 2
        }
    }
    
    @classmethod
    def get_policy(cls, language: str) -> Dict:
        """Get policy configuration for a language.
        
        Args:
            language: Language code (ASL, ISL, BSL)
            
        Returns:
            Dictionary with policy configuration
            
        Raises:
            ValueError: If language is not supported
        """
        language = language.upper()
        if language not in cls.POLICIES:
            raise ValueError(f"Unsupported language: {language}")
        return cls.POLICIES[language].copy()
    
    @classmethod
    def get_confidence_threshold(cls, language: str) -> float:
        """Get recommended confidence threshold for language."""
        policy = cls.get_policy(language)
        return (policy["min_confidence"] + policy["max_confidence"]) / 2
    
    @classmethod
    def get_smoothing_window(cls, language: str) -> int:
        """Get smoothing window size for language."""
        policy = cls.get_policy(language)
        return policy["smoothing_frames"]


class PredictionStability:
    """Production-ready prediction stability system.
    
    Ensures predictions are stable and consistent before display.
    Implements language-specific stability requirements.
    """
    
    def __init__(self, language: str):
        """Initialize stability system for a specific language.
        
        Args:
            language: Target sign language (ASL, ISL, BSL)
        """
        self.language = language.upper()
        self.policy = LanguagePolicy.get_policy(self.language)
        self.stability_frames = self.policy["stability_frames"]
        
        # Tracking variables
        self.current_prediction = ""
        self.stable_count = 0
        self.last_valid_prediction = ""
        self.smoothing_buffer: Deque[str] = deque(maxlen=10)
    
    def update(self, prediction: str, confidence: float, threshold: float) -> str:
        """Update stability system with new prediction.
        
        Args:
            prediction: Current prediction (alphabet letter or "Unknown")
            confidence: Prediction confidence score
            threshold: Confidence threshold for validity
            
        Returns:
            Stable prediction to display
        """
        # Reset if prediction is below threshold
        if confidence < threshold or prediction == "Unknown":
            self._reset()
            return "Unknown"
        
        # Add to smoothing buffer
        self.smoothing_buffer.append(prediction)
        
        # Check if prediction is stable
        if self._is_stable():
            self.current_prediction = prediction
            self.stable_count += 1
            
            # Return prediction if stable for required frames
            if self.stable_count >= self.stability_frames:
                self.last_valid_prediction = prediction
                return prediction
        else:
            # Prediction changed - reset stability
            self._reset_stability()
            self.current_prediction = prediction
        
        # Return last valid prediction or Unknown
        return self.last_valid_prediction if self.last_valid_prediction else "Unknown"
    
    def _is_stable(self) -> bool:
        """Check if current prediction is stable across buffer."""
        if len(self.smoothing_buffer) < 3:
            return True  # Allow early predictions
        
        # Check if most recent predictions are the same
        recent = list(self.smoothing_buffer)[-3:]
        return all(p == recent[0] for p in recent)
    
    def _reset(self) -> None:
        """Reset all tracking when inference is skipped."""
        self.current_prediction = ""
        self.stable_count = 0
        self.smoothing_buffer.clear()
    
    def _reset_stability(self) -> None:
        """Reset stability count when prediction changes."""
        self.stable_count = 0
    
    def reset_for_missing_hand(self) -> None:
        """Reset when hand detection fails (critical for gating)."""
        self._reset()
        self.last_valid_prediction = ""
class InferenceGate:
    """Enhanced inference gating with strict hand presence validation.
    
    CRITICAL: Never run model inference without valid hands.
    Implements language-specific hand requirements.
    """
    
    def __init__(self, min_roi_size: int = 80):
        """Initialize inference gate with quality thresholds.
        
        Args:
            min_roi_size: Minimum ROI dimension in pixels (default: 80px)
        """
        self.min_roi_size = min_roi_size
    
    def validate_hand_presence(self, 
                               hand_landmarks: List[np.ndarray], 
                               language: str) -> Tuple[bool, str]:
        """Validate hand presence according to language requirements.
        
        Args:
            hand_landmarks: List of detected hand landmark arrays
            language: Target sign language
            
        Returns:
            Tuple[bool, str]: (is_valid, status_message)
        """
        detected_hands = len(hand_landmarks)
        
        try:
            policy = LanguagePolicy.get_policy(language)
            required_hands = policy["required_hands"]
        except ValueError:
            required_hands = 1
        
        if detected_hands == 0:
            return False, "No Hand"
        
        if language in ["ISL", "BSL"] and detected_hands < 2:
            return False, "Show Both Hands"
        
        if language == "ASL" and detected_hands >= 1:
            return True, "OK"
        
        if language in ["ISL", "BSL"] and detected_hands >= 2:
            return True, "OK"
        
        return False, "No Hand"
    
    def validate_roi(self, roi: np.ndarray) -> Tuple[bool, str]:
        """Validate ROI for inference readiness.
        
        Args:
            roi: Region of interest image
            
        Returns:
            Tuple[bool, str]: (is_valid, status_message)
        """
        if roi is None:
            return False, "No Hand"
        
        if roi.size == 0:
            return False, "No Hand"
        
        if roi.shape[0] < self.min_roi_size or roi.shape[1] < self.min_roi_size:
            return False, "No Hand"
        
        return True, "OK"
    
    def should_infer(self, hand_valid: bool, roi_valid: bool) -> bool:
        """Determine if inference should proceed.
        
        Args:
            hand_valid: Hand presence validation result
            roi_valid: ROI quality validation result
            
        Returns:
            bool: True if inference should proceed
        """
        return hand_valid and roi_valid


def _open_camera(
    preferred_index: int,
    backend_choice: str,
    frame_width: int,
    frame_height: int,
    fourcc: str,
) -> Tuple[cv2.VideoCapture, int, str]:
    """Open a webcam robustly by trying multiple indices and OpenCV backends.

    Returns:
        (cap, chosen_index, chosen_backend_name)
    """

    backend_map: Dict[str, Optional[int]] = {
        "auto": None,
        "default": None,
        "any": cv2.CAP_ANY,
        "dshow": cv2.CAP_DSHOW,
        "msmf": cv2.CAP_MSMF,
        "vfw": cv2.CAP_VFW,
    }

    if backend_choice not in backend_map:
        raise ValueError(f"Invalid camera_backend='{backend_choice}'")

    # Try the provided index first, then a few common alternatives.
    indices_to_try = [preferred_index] + [i for i in range(0, 5) if i != preferred_index]

    # If user forces a backend, try only that; otherwise try a reasonable order.
    if backend_choice == "auto":
        # Order matters: many Windows machines work best with default or MSMF.
        backends_to_try: List[Tuple[str, Optional[int]]] = [
            ("default", None),
            ("msmf", cv2.CAP_MSMF),
            ("dshow", cv2.CAP_DSHOW),
            ("any", cv2.CAP_ANY),
            ("vfw", cv2.CAP_VFW),
        ]
    else:
        backend_id = backend_map[backend_choice]
        backends_to_try = [(backend_choice, backend_id)]

    last_error: Optional[str] = None
    last_tried: Optional[Tuple[int, str]] = None

    fourcc_clean = (fourcc or "").strip().upper()
    for backend_name, backend_id in backends_to_try:
        for idx in indices_to_try:
            try:
                print(f"Trying camera: index={idx}, backend={backend_name}")
                last_tried = (idx, backend_name)
                cap = cv2.VideoCapture(idx) if backend_id is None else cv2.VideoCapture(idx, backend_id)

                if not cap.isOpened():
                    cap.release()
                    last_error = f"Failed to open index={idx} with backend={backend_name}"
                    continue

                # Apply capture settings before warmup (can fix MSMF grabFrame issues).
                if frame_width > 0:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(frame_width))
                if frame_height > 0:
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(frame_height))
                if fourcc_clean:
                    cap.set(
                        cv2.CAP_PROP_FOURCC,
                        cv2.VideoWriter_fourcc(*fourcc_clean),
                    )

                # Validate that the camera can actually stream frames (not just 'opened').
                warmup_ok = False
                for _ in range(20):
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        warmup_ok = True
                        break
                    time.sleep(0.03)

                if warmup_ok:
                    print(f"Camera opened: index={idx}, backend={backend_name}")
                    return cap, idx, backend_name

                cap.release()
                last_error = (
                    f"Opened but could not read frames from index={idx} with backend={backend_name}"
                )
            except Exception as e:
                last_error = f"Exception opening index={idx} with backend={backend_name}: {e}"

    tried_str = (
        f"Last tried: index={last_tried[0]}, backend={last_tried[1]}. " if last_tried else ""
    )
    raise RuntimeError(
        "Could not open any webcam (or no backend could read frames). "
        f"{tried_str}"
        "Try: --camera_index 1 (or 2/3/4), or force a backend with --camera_backend default/msmf/dshow/any. "
        "Also check Windows Settings -> Privacy & security -> Camera, and ensure no other app is using the camera. "
        f"Last error: {last_error}"
    )


def _decide_output(
    full_label: str,
    confidence: float,
    selected_language: str,
    confidence_threshold: float,
    label_to_alphabet: Dict[str, str],
) -> Tuple[str, str, float]:
    """Return (display_label, full_label, confidence).
    
    Note: Language filtering is no longer needed since we load the correct
    model for each selected language. We only need to filter by confidence
    and extract alphabet characters.
    """
    if confidence < confidence_threshold:
        return "Unknown", full_label, confidence

    # Extract alphabet from label (handles both "A" and "ASL_A" formats)
    alphabet = label_to_alphabet.get(full_label)
    if not alphabet:
        # Try parsing as language-prefixed label
        _, alphabet = _parse_language_and_alphabet(full_label)
    
    # If still no alphabet, use the label directly if it's a single letter
    if not alphabet and len(full_label.strip()) == 1:
        alphabet = full_label.strip().upper()

    if not alphabet or not ('A' <= alphabet <= 'Z'):
        return "Unknown", full_label, confidence

    return alphabet, full_label, confidence


class TTSManager:
    """Manages text-to-speech with debouncing to avoid repeated speech."""
    
    def __init__(self, stable_frames: int = 5):
        """Initialize TTS engine and debouncing parameters.
        
        Args:
            stable_frames: Number of consecutive frames with same prediction before speaking
        """
        self.stable_frames = stable_frames
        self.last_spoken = ""
        self.stable_count = 0
        self.engine = None
        self._init_engine()
    
    def _init_engine(self) -> None:
        """Initialize the pyttsx3 TTS engine."""
        try:
            self.engine = pyttsx3.init()
            # Configure voice properties for clearer speech
            self.engine.setProperty('rate', 150)  # Slightly slower for clarity
            self.engine.setProperty('volume', 0.9)  # Good volume level
        except Exception as e:
            print(f"Warning: Could not initialize TTS engine: {e}")
            self.engine = None
    
    def should_speak(self, prediction: str) -> bool:
        """Determine if prediction should be spoken based on stability and changes.
        
        Args:
            prediction: Current alphabet prediction (empty string for "Unknown")
            
        Returns:
            True if the prediction should be spoken
        """
        if not prediction or prediction == "Unknown":
            # Reset stability counter for unknown predictions
            self.stable_count = 0
            return False
        
        if prediction == self.last_spoken:
            # Same as last spoken - don't repeat
            return False
        
        # Check if this is a new prediction or continuing the same one
        if not hasattr(self, 'last_prediction') or prediction != self.last_prediction:
            # New prediction - reset counter and start counting stability
            self.stable_count = 1
            self.last_prediction = prediction
            return False
        
        # Counting stability for the same prediction
        self.stable_count += 1
        return self.stable_count >= self.stable_frames
    
    def speak(self, text: str) -> None:
        """Speak the given text asynchronously without blocking.
        
        Args:
            text: Text to speak (should be a single alphabet letter)
        """
        if not self.engine or not text:
            return
        
        try:
            # Run speech in separate thread to avoid blocking video loop
            def speak_async():
                try:
                    self.engine.say(text)
                    self.engine.runAndWait()
                except Exception:
                    pass  # Ignore speech errors to keep video running
            
            import threading
            thread = threading.Thread(target=speak_async, daemon=True)
            thread.start()
            
            # Update last spoken to avoid repetition
            self.last_spoken = text
            self.stable_count = 0
            
        except Exception as e:
            print(f"TTS error: {e}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time sign recognition (language-aware)")
    parser.add_argument(
        "--selected_language",
        type=lambda s: s.upper(),
        required=True,
        choices=["ASL", "ISL", "BSL"],
        help="Language selected by the user (ASL, ISL, or BSL).",
    )
    parser.add_argument(
        "--confidence_threshold",
        type=float,
        default=0.75,
        help="Minimum confidence to accept a prediction; otherwise output Unknown.",
    )
    parser.add_argument(
        "--smoothing_window",
        type=int,
        default=5,
        help="Number of recent frames to average probabilities over (reduces flicker).",
    )
    parser.add_argument(
        "--camera_index",
        type=int,
        default=0,
        help="Webcam index for OpenCV VideoCapture.",
    )
    parser.add_argument(
        "--camera_backend",
        type=str,
        default="auto",
        choices=["auto", "default", "any", "dshow", "msmf", "vfw"],
        help="OpenCV video backend. Use 'auto' to try multiple backends.",
    )
    parser.add_argument(
        "--frame_width",
        type=int,
        default=640,
        help="Requested capture width (best-effort).",
    )
    parser.add_argument(
        "--frame_height",
        type=int,
        default=480,
        help="Requested capture height (best-effort).",
    )
    parser.add_argument(
        "--fourcc",
        type=str,
        default="MJPG",
        help="Requested FourCC codec for capture (e.g., MJPG, YUY2).",
    )
    parser.add_argument(
        "--enable_tts",
        action="store_true",
        help="Enable text-to-speech for spoken alphabet predictions.",
    )
    parser.add_argument(
        "--tts_stable_frames",
        type=int,
        default=5,
        help="Number of consecutive stable frames before speaking (requires --enable_tts).",
    )

    args = parser.parse_args()

    # Basic runtime diagnostics (helps avoid interpreter/env confusion).
    print(f"Python executable: {sys.executable}")
    print(f"OpenCV version: {cv2.__version__}")

    _try_disable_gpu()

    # Initialize model registry and load selected model
    registry = get_global_registry()
    
    if not registry.is_language_supported(args.selected_language):
        available = registry.get_available_languages()
        raise ValueError(
            f"Unsupported language: {args.selected_language}. "
            f"Available languages: {available}"
        )
    
    model, labels_meta = registry.get_model(args.selected_language)
    class_names: List[str] = labels_meta.class_names

    img_size = labels_meta.img_size
    channels = labels_meta.channels

    # Use metadata mappings (backward compatibility)
    label_to_language: Dict[str, str] = labels_meta.label_to_language
    label_to_alphabet: Dict[str, str] = labels_meta.label_to_alphabet


    cap, chosen_index, chosen_backend = _open_camera(
        preferred_index=int(args.camera_index),
        backend_choice=str(args.camera_backend).lower(),
        frame_width=int(args.frame_width),
        frame_height=int(args.frame_height),
        fourcc=str(args.fourcc),
    )

    # Note: warmup validation is done inside _open_camera.

    # Phase 3: Initialize production-ready three-layer perception architecture
    detector = HandDetector()
    roi_aggregator = ROIAggregator(padding=20)
    inference_gate = InferenceGate(min_roi_size=80)
    
    # Initialize language-specific components
    language_policy = LanguagePolicy.get_policy(args.selected_language)
    confidence_threshold = LanguagePolicy.get_confidence_threshold(args.selected_language)
    smoothing_window = LanguagePolicy.get_smoothing_window(args.selected_language)
    stability_manager = PredictionStability(args.selected_language)

    # Initialize TTS manager if enabled
    tts_manager = None
    if args.enable_tts:
        tts_manager = TTSManager(stable_frames=int(args.tts_stable_frames))

    probs_window: Deque[np.ndarray] = deque(maxlen=smoothing_window)

    last_time = time.time()
    fps = 0.0

    # Ensure camera and windows always close (even on exceptions / Ctrl+C).
    def _cleanup() -> None:
        try:
            cap.release()
        except Exception:
            pass
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass

    atexit.register(_cleanup)

    def _sigint_handler(_signum: int, _frame_obj: object) -> None:
        _cleanup()
        raise KeyboardInterrupt

    try:
        signal.signal(signal.SIGINT, _sigint_handler)
    except Exception:
        pass

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError(
                    "Lost webcam stream (failed to read frame). "
                    "This can happen if another app takes the camera. Try restarting the script or switching --camera_index."
                )

            # ========================================
            # PHASE 3: PRODUCTION-GRADE THREE-LAYER PERCEPTION
            # ========================================

            # Layer 1: Hand Detection
            hand_landmarks, detection_mode = detector.detect_hands(frame)
            
            # Layer 2: Enhanced Hand Presence Gating (CRITICAL)
            hand_valid, hand_status = inference_gate.validate_hand_presence(
                hand_landmarks, args.selected_language
            )
            
            # Layer 3: Language-Aware ROI Aggregation
            roi = None
            roi_valid = False
            
            if hand_valid:
                roi, roi_status = roi_aggregator.extract_roi(
                    frame_bgr=frame,
                    hand_landmarks=hand_landmarks,
                    language=args.selected_language
                )
                roi_valid, _ = inference_gate.validate_roi(roi)
            
            # Initialize display values
            display_label = hand_status if not hand_valid else "Unknown"
            display_conf = 0.0
            
            # CRITICAL: Only proceed with inference if all gates pass
            if inference_gate.should_infer(hand_valid, roi_valid):
                # All validations passed - proceed with inference
                try:
                    x = _preprocess_roi(roi, img_size=img_size, channels=channels)
                    # Use model() directly for single prediction instead of model.predict()
                    probs = model(x, training=False)[0].numpy()
                    probs = np.array(probs, dtype=np.float32)  # Ensure NumPy format for smoothing
                except Exception as e:
                    # If preprocessing fails, treat as unknown
                    probs = np.zeros((len(class_names),), dtype=np.float32)
                    print(f"Prediction error: {type(e).__name__}: {e}")

                probs_window.append(probs)
                smoothed = _smooth_probs(probs_window) if len(probs_window) > 0 else probs

                pred_idx = int(np.argmax(smoothed)) if smoothed.size else 0
                pred_conf = float(smoothed[pred_idx]) if smoothed.size else 0.0
                pred_full_label = class_names[pred_idx] if pred_idx < len(class_names) else ""

                raw_prediction, _, _ = _decide_output(
                    full_label=pred_full_label,
                    confidence=pred_conf,
                    selected_language=args.selected_language,
                    confidence_threshold=confidence_threshold,
                    label_to_alphabet=label_to_alphabet,
                )
                
                # Apply production-ready stability logic
                display_label = stability_manager.update(raw_prediction, pred_conf, confidence_threshold)
                display_conf = pred_conf

                # Handle text-to-speech if enabled
                if tts_manager and display_label not in ["Unknown", "No Hand", "Show Both Hands"]:
                    if tts_manager.should_speak(display_label):
                        tts_manager.speak(display_label)
            else:
                # INFERENCE GATED: Reset all buffers to prevent false predictions
                probs_window.clear()
                stability_manager.reset_for_missing_hand()
                display_label = hand_status  # "No Hand" or "Show Both Hands"

            # FPS calculation.
            now = time.time()
            dt = now - last_time
            last_time = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)

            # Draw UI overlays with production-grade feedback
            # Draw bounding boxes for detected hands (visual feedback)
            if detection_mode == "mediapipe" and hand_landmarks:
                for i, landmarks in enumerate(hand_landmarks):
                    x_coords = landmarks[:, 0]
                    y_coords = landmarks[:, 1]
                    x1 = max(int(np.min(x_coords)) - 20, 0)
                    y1 = max(int(np.min(y_coords)) - 20, 0)
                    x2 = min(int(np.max(x_coords)) + 20, frame.shape[1] - 1)
                    y2 = min(int(np.max(y_coords)) + 20, frame.shape[0] - 1)
                    
                    # Color coding: Green = valid for inference, Red = blocked
                    can_infer = inference_gate.should_infer(hand_valid, roi_valid)
                    color = (0, 255, 0) if can_infer else (0, 0, 255)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    
                    # Label hand number
                    cv2.putText(frame, f"Hand {i+1}", (x1, y1-10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

            # Display status and prediction with clear visual hierarchy
            if display_label in ["No Hand", "Show Both Hands"]:
                # Show missing hand message in red (critical feedback)
                cv2.putText(
                    frame,
                    display_label,
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )
            else:
                # Show language, prediction, and confidence
                status_color = (0, 0, 255) if display_label == "Unknown" else (255, 255, 255)
                text = f"{args.selected_language} | {display_label} | {display_conf:.2f}"
                cv2.putText(
                    frame,
                    text,
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    status_color,
                    2,
                    cv2.LINE_AA,
                )

            # System information (smaller, less prominent)
            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            # Debug information (minimal, for development)
            mode_text = f"Mode: {detection_mode} | Hands: {len(hand_landmarks)} | Valid: {hand_valid and roi_valid}"
            cv2.putText(
                frame,
                mode_text,
                (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (200, 200, 200),
                1,
                cv2.LINE_AA,
            )

            cv2.imshow("Sign Recognition", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
    finally:
        _cleanup()


if __name__ == "__main__":
    main()
