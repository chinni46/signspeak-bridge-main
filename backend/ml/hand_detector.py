"""hand_detector.py

Production-ready hand detection module with two-hand support for sign language recognition.

Features:
- MediaPipe-based hand detection
- Support for 0, 1, or 2 hands
- Hand landmark normalization
- Confidence-based filtering
- Structured logging
"""

import logging
from typing import List, Tuple, Optional, Dict, Any
import numpy as np
import cv2

try:
    import mediapipe as mp
    from mediapipe.framework.formats import landmark_pb2
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False
    logging.warning("MediaPipe not available. Hand detection will be disabled.")

logger = logging.getLogger(__name__)

class HandDetector:
    """Advanced hand detection with two-hand support for sign language recognition."""
    
    def __init__(self, 
                 max_num_hands: int = 2,
                 min_detection_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5,
                 static_image_mode: bool = False):
        """
        Initialize hand detector.
        
        Args:
            max_num_hands: Maximum number of hands to detect (1 or 2)
            min_detection_confidence: Minimum confidence for hand detection
            min_tracking_confidence: Minimum confidence for hand tracking
            static_image_mode: Whether to treat input images as static
        """
        self.max_num_hands = max_num_hands
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self.static_image_mode = static_image_mode
        
        if not MEDIAPIPE_AVAILABLE:
            logger.error("MediaPipe is not available. Cannot initialize hand detector.")
            self.hands = None
            return
            
        try:
            self.mp_hands = mp.solutions.hands
            self.mp_drawing = mp.solutions.drawing_utils
            self.mp_drawing_styles = mp.solutions.drawing_styles
            
            self.hands = self.mp_hands.Hands(
                static_image_mode=static_image_mode,
                max_num_hands=max_num_hands,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence
            )
            
            logger.info(f"Hand detector initialized: max_hands={max_num_hands}, "
                       f"detection_conf={min_detection_confidence}, "
                       f"tracking_conf={min_tracking_confidence}")
                       
        except Exception as e:
            logger.error(f"Failed to initialize MediaPipe hands: {e}")
            self.hands = None
    
    def detect_hands(self, image_bgr: np.ndarray) -> Dict[str, Any]:
        """
        Detect hands in the input image.
        
        Args:
            image_bgr: Input image in BGR format
            
        Returns:
            Dictionary containing:
            - 'hands_detected': Number of hands detected (0, 1, or 2)
            - 'landmarks': List of landmark arrays for each detected hand
            - 'handedness': List of handedness labels ('Left' or 'Right')
            - 'detection_confidence': List of detection confidence scores
            - 'status': Status message for frontend
        """
        if self.hands is None:
            logger.warning("Hand detector not initialized")
            return {
                'hands_detected': 0,
                'landmarks': [],
                'handedness': [],
                'detection_confidence': [],
                'status': 'Hand detection unavailable'
            }
        
        try:
            # Convert BGR to RGB for MediaPipe
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            
            # Process the image
            results = self.hands.process(image_rgb)
            
            if not results.multi_hand_landmarks:
                logger.debug("No hands detected")
                return {
                    'hands_detected': 0,
                    'landmarks': [],
                    'handedness': [],
                    'detection_confidence': [],
                    'status': 'No Hand'
                }
            
            # Extract landmarks and handedness
            landmarks_list = []
            handedness_list = []
            confidence_list = []
            
            for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                # Extract landmarks as numpy array
                landmarks = []
                for landmark in hand_landmarks.landmark:
                    landmarks.extend([landmark.x, landmark.y, landmark.z])
                landmarks = np.array(landmarks).reshape(-1, 3)
                landmarks_list.append(landmarks)
                
                # Get handedness if available
                if results.multi_handedness and idx < len(results.multi_handedness):
                    handedness = results.multi_handedness[idx].classification[0].label
                    confidence = results.multi_handedness[idx].classification[0].score
                    handedness_list.append(handedness)
                    confidence_list.append(confidence)
                else:
                    handedness_list.append('Unknown')
                    confidence_list.append(0.0)
            
            hands_detected = len(landmarks_list)
            
            # Generate appropriate status message
            if hands_detected == 1:
                status = "One Hand Detected"
            elif hands_detected == 2:
                status = "Two Hands Detected"
            else:
                status = "Multiple Hands Detected"
            
            logger.info(f"Detected {hands_detected} hand(s): {handedness_list}")
            
            return {
                'hands_detected': hands_detected,
                'landmarks': landmarks_list,
                'handedness': handedness_list,
                'detection_confidence': confidence_list,
                'status': status
            }
            
        except Exception as e:
            logger.error(f"Error in hand detection: {e}")
            return {
                'hands_detected': 0,
                'landmarks': [],
                'handedness': [],
                'detection_confidence': [],
                'status': 'Detection Error'
            }
    
    def normalize_landmarks(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Normalize hand landmarks for consistent model input.
        
        Args:
            landmarks: Raw landmarks array of shape (21, 3)
            
        Returns:
            Normalized landmarks array
        """
        if landmarks.size == 0:
            return landmarks
        
        try:
            # Normalize to wrist (landmark 0) as origin
            wrist = landmarks[0].copy()
            normalized = landmarks - wrist
            
            # Scale by hand size (distance from wrist to middle finger MCP)
            middle_mcp = landmarks[9]  # Middle finger MCP joint
            hand_size = np.linalg.norm(middle_mcp - wrist)
            
            if hand_size > 0:
                normalized = normalized / hand_size
            
            return normalized
            
        except Exception as e:
            logger.error(f"Error normalizing landmarks: {e}")
            return landmarks
    
    def extract_roi_from_hands(self, 
                              image_bgr: np.ndarray, 
                              hand_results: Dict[str, Any],
                              padding: float = 0.2) -> Optional[np.ndarray]:
        """
        Extract region of interest around detected hands.
        
        Args:
            image_bgr: Input image in BGR format
            hand_results: Results from detect_hands()
            padding: Additional padding around the hand ROI (as fraction)
            
        Returns:
            Cropped ROI image or None if no hands detected
        """
        if hand_results['hands_detected'] == 0:
            return None
        
        try:
            # Get image dimensions
            h, w = image_bgr.shape[:2]
            
            # Find bounding box that encompasses all detected hands
            min_x, min_y = w, h
            max_x, max_y = 0, 0
            
            for landmarks in hand_results['landmarks']:
                # Convert normalized coordinates to pixel coordinates
                x_coords = landmarks[:, 0] * w
                y_coords = landmarks[:, 1] * h
                
                min_x = min(min_x, np.min(x_coords))
                min_y = min(min_y, np.min(y_coords))
                max_x = max(max_x, np.max(x_coords))
                max_y = max(max_y, np.max(y_coords))
            
            # Add padding
            box_width = max_x - min_x
            box_height = max_y - min_y
            padding_x = box_width * padding
            padding_y = box_height * padding
            
            min_x = max(0, int(min_x - padding_x))
            min_y = max(0, int(min_y - padding_y))
            max_x = min(w, int(max_x + padding_x))
            max_y = min(h, int(max_y + padding_y))
            
            # Extract ROI
            roi = image_bgr[min_y:max_y, min_x:max_x]
            
            logger.debug(f"Extracted ROI: {roi.shape} from bbox ({min_x},{min_y}) to ({max_x},{max_y})")
            
            return roi
            
        except Exception as e:
            logger.error(f"Error extracting ROI: {e}")
            return None
    
    def draw_hand_landmarks(self, 
                           image_bgr: np.ndarray, 
                           hand_results: Dict[str, Any]) -> np.ndarray:
        """
        Draw hand landmarks on the image for visualization.
        
        Args:
            image_bgr: Input image in BGR format
            hand_results: Results from detect_hands()
            
        Returns:
            Image with landmarks drawn
        """
        if self.hands is None or hand_results['hands_detected'] == 0:
            return image_bgr
        
        try:
            # Convert BGR to RGB for MediaPipe drawing
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            
            # Create a temporary results object for drawing
            # This is a workaround since we need the original MediaPipe results
            # For now, we'll draw bounding boxes instead
            
            annotated_image = image_bgr.copy()
            
            # Draw bounding boxes and labels
            h, w = annotated_image.shape[:2]
            
            for i, (landmarks, handedness, confidence) in enumerate(zip(
                hand_results['landmarks'], 
                hand_results['handedness'], 
                hand_results['detection_confidence']
            )):
                # Convert normalized coordinates to pixel coordinates
                x_coords = landmarks[:, 0] * w
                y_coords = landmarks[:, 1] * h
                
                min_x, min_y = np.min(x_coords), np.min(y_coords)
                max_x, max_y = np.max(x_coords), np.max(y_coords)
                
                # Draw bounding box
                cv2.rectangle(annotated_image, 
                           (int(min_x), int(min_y)), 
                           (int(max_x), int(max_y)), 
                           (0, 255, 0), 2)
                
                # Draw label
                label = f"{handedness} ({confidence:.2f})"
                cv2.putText(annotated_image, label,
                           (int(min_x), int(min_y) - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            return annotated_image
            
        except Exception as e:
            logger.error(f"Error drawing landmarks: {e}")
            return image_bgr
    
    def cleanup(self):
        """Clean up resources."""
        if self.hands:
            self.hands.close()
            logger.info("Hand detector resources cleaned up")
