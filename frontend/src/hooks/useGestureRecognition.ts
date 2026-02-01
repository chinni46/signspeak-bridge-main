import { useState, useCallback, useRef, useEffect } from 'react';

interface GestureResult {
  gesture: string;
  confidence: number;
  language: string;
}

interface HandLandmark {
  x: number;
  y: number;
  z: number;
}

interface MotionData {
  velocity: { x: number; y: number };
  acceleration: { x: number; y: number };
  direction: string;
  magnitude: number;
}

// Motion tracking for dynamic gestures
const motionHistory: HandLandmark[][] = [];
const maxMotionHistory = 10;

function analyzeMotion(currentLandmarks: HandLandmark[]): MotionData | null {
  if (motionHistory.length < 2) return null;
  
  const prevLandmarks = motionHistory[motionHistory.length - 2];
  const wrist = currentLandmarks[0];
  const prevWrist = prevLandmarks[0];
  
  // Calculate velocity
  const velocity = {
    x: (wrist.x - prevWrist.x) * 30, // Scale for visibility
    y: (wrist.y - prevWrist.y) * 30
  };
  
  // Calculate acceleration (simplified)
  const acceleration = { x: velocity.x * 0.5, y: velocity.y * 0.5 };
  
  // Determine direction and magnitude
  const magnitude = Math.sqrt(velocity.x ** 2 + velocity.y ** 2);
  let direction = 'none';
  
  if (magnitude > 0.1) {
    const angle = Math.atan2(velocity.y, velocity.x) * (180 / Math.PI);
    if (angle > -45 && angle <= 45) direction = 'right';
    else if (angle > 45 && angle <= 135) direction = 'down';
    else if (angle > 135 || angle <= -135) direction = 'left';
    else direction = 'up';
  }
  
  return { velocity, acceleration, direction, magnitude };
}

// Gesture definitions for each sign language
const gestureDefinitions = {
  ASL: {
    'A': 'A - Fist with thumb beside',
    'B': 'B - Flat hand, fingers together',
    'C': 'C - Curved hand',
    'D': 'D - Index finger up, others curved',
    'E': 'E - Clenched fist with thumb on top',
    'F': 'F - Thumb touches index and middle',
    'G': 'G - Index finger pointing sideways',
    'H': 'H - Index and middle pointing sideways',
    'I': 'I - Pinky finger up',
    'J': 'J - Pinky drawing a J shape',
    'K': 'K - Index and middle up, thumb between',
    'L': 'L - Thumb and index forming L',
    'M': 'M - Three fingers down over thumb',
    'N': 'N - Two fingers down over thumb',
    'O': 'O - All fingertips touching thumb',
    'P': 'P - Downward K shape',
    'Q': 'Q - Downward G shape',
    'R': 'R - Index and middle crossed',
    'S': 'S - Fist with thumb over fingers',
    'T': 'T - Fist with thumb between index and middle',
    'U': 'U - Index and middle up together',
    'V': 'V - Peace sign',
    'W': 'W - Index, middle, ring up together',
    'X': 'X - Bent index finger',
    'Y': 'Y - Thumb and pinky up',
    'Z': 'Z - Index drawing Z shape',
    '1': '1 - Index finger up',
    '2': '2 - Index and middle up',
    '3': '3 - Index, middle, ring up',
    '4': '4 - All fingers up except thumb',
    '5': '5 - Open hand',
    'Hello': 'Hello - Wave motion with open hand',
    'Goodbye': 'Goodbye - Waving motion with open hand',
    'Thank You': 'Thank You - Hand from chin outward',
    'Please': 'Please - Circular motion on chest',
    'Sorry': 'Sorry - Circular motion on chest',
    'Yes': 'Yes - Fist nodding motion',
    'No': 'No - Index finger wagging motion',
    'Good': 'Good - Thumbs up',
    'Bad': 'Bad - Thumbs down',
    'I Love You': 'I Love You - Pinky, index, and thumb extended',
    'Help': 'Help - Fist on palm, then lift',
    'Stop': 'Stop - Flat hand up, palm out',
    'Come': 'Come - Beckoning motion',
    'Go': 'Go - Pointing forward motion',
    'Food': 'Food - Fingers to mouth',
    'Water': 'Water - W motion at mouth',
    'Bathroom': 'Bathroom - T motion at shoulder',
    'Home': 'Home - O signs at cheek and chin',
    'Work': 'Work - Fist pounding motion',
    'School': 'School - Clapping hands',
    'Friend': 'Friend - Interlocking index fingers',
    'Family': 'Family - F signs circling',
    'Money': 'Money - Rubbing thumb and index',
    'Time': 'Time - Tap wrist',
    'Today': 'Today - Both Y signs forward',
    'Tomorrow': 'Tomorrow - Both Y signs forward and up',
    'Yesterday': 'Yesterday - Both Y signs backward',
  },
  BSL: {
    'A': 'A - Fist with thumb on side',
    'B': 'B - Flat hand, fingers together',
    'C': 'C - Curved hand',
    'D': 'D - Index finger up, others curved',
    'E': 'E - Clenched fist',
    'F': 'F - Thumb and index touch',
    'G': 'G - Pointing sideways',
    'H': 'H - Two fingers pointing sideways',
    'I': 'I - Pinky finger up',
    'J': 'J - Pinky drawing J',
    'K': 'K - Index and middle up, thumb between',
    'L': 'L - Thumb and index L shape',
    'M': 'M - Three fingers over thumb',
    'N': 'N - Two fingers over thumb',
    'O': 'O - Fingertips touch thumb',
    'P': 'P - Downward K',
    'Q': 'Q - Downward G',
    'R': 'R - Crossed fingers',
    'S': 'S - Fist with thumb over',
    'T': 'T - Fist with thumb between',
    'U': 'U - Two fingers up',
    'V': 'V - Peace sign',
    'W': 'W - Three fingers up',
    'X': 'X - Hooked index',
    'Y': 'Y - Thumb and pinky up',
    'Z': 'Z - Index draws Z',
    'Hello': 'Hello - Wave with palm out',
    'Goodbye': 'Goodbye - Waving motion',
    'Thank You': 'Thank You - Flat hand from chin',
    'Please': 'Please - Circular motion',
    'Sorry': 'Sorry - Circular motion on chest',
    'Yes': 'Yes - Nodding fist',
    'No': 'No - Finger wag',
    'Good': 'Good - Thumbs up',
    'Bad': 'Bad - Thumbs down',
    'Help': 'Help - One fist on other palm',
    'Stop': 'Stop - Hand up, palm forward',
    'Come': 'Come - Beckoning',
    'Go': 'Go - Pointing forward',
    'Food': 'Food - Fingers to lips',
    'Water': 'Water - W at mouth',
    'Home': 'Home - Flat hands at cheeks',
    'Work': 'Work - Tap wrist',
    'Friend': 'Friend - Hooked index fingers',
    'Family': 'Family - F signs circle',
    'Money': 'Money - Rub thumb and index',
    'Time': 'Time - Tap wrist',
  },
  ISL: {
    'A': 'A - Fist with thumb on side',
    'B': 'B - Flat hand up',
    'C': 'C - Curved hand',
    'D': 'D - Index up, others down',
    'E': 'E - Fist with thumb on fingers',
    'F': 'F - Thumb touches all fingers',
    'G': 'G - Index pointing sideways',
    'H': 'H - Two fingers pointing sideways',
    'I': 'I - Pinky up',
    'J': 'J - Pinky drawing J',
    'K': 'K - Index and middle up, thumb out',
    'L': 'L - Thumb and index L',
    'M': 'M - Three fingers over thumb',
    'N': 'N - Two fingers over thumb',
    'O': 'O - Circle with thumb and fingers',
    'P': 'P - Downward K',
    'Q': 'Q - Downward G',
    'R': 'R - Crossed fingers',
    'S': 'S - Fist with thumb over',
    'T': 'T - Fist with thumb between',
    'U': 'U - Two fingers up together',
    'V': 'V - Peace sign',
    'W': 'W - Three fingers up',
    'X': 'X - Bent index',
    'Y': 'Y - Thumb and pinky up',
    'Z': 'Z - Index draws Z',
    'Namaste': 'Namaste - Palms together',
    'Hello': 'Hello - Right hand wave',
    'Goodbye': 'Goodbye - Waving hand',
    'Thank You': 'Thank You - Hand to forehead',
    'Please': 'Please - Flat hand on chest',
    'Sorry': 'Sorry - Hand on heart',
    'Yes': 'Yes - Head nod with hand',
    'No': 'No - Hand wave side to side',
    'Good': 'Good - Thumbs up',
    'Bad': 'Bad - Thumbs down',
    'Help': 'Help - Hands clasped',
    'Stop': 'Stop - Hand up, palm out',
    'Come': 'Come - Beckoning with palm down',
    'Go': 'Go - Pointing forward',
    'Food': 'Food - Bringing hand to mouth',
    'Water': 'Water - W motion at mouth',
    'Home': 'Home - Hands cupped',
    'Work': 'Work - Fist pounding',
    'School': 'School - Hands clapping',
    'Friend': 'Friend - Hands shaking',
    'Family': 'Family - Circular motion',
    'Money': 'Money - Rubbing fingers',
    'Time': 'Time - Tap wrist',
    'Today': 'Today - Flat hand forward',
    'Tomorrow': 'Tomorrow - Flat hand forward and up',
    'Yesterday': 'Yesterday - Flat hand backward',
  },
};

// Helper functions for advanced hand analysis
function calculatePalmNormal(landmarks: HandLandmark[]): { x: number; y: number; z: number } {
  const wrist = landmarks[0];
  const middleMcp = landmarks[9];
  const pinkyMcp = landmarks[17];
  
  // Create vectors from wrist to middle and pinky MCP joints
  const v1 = { x: middleMcp.x - wrist.x, y: middleMcp.y - wrist.y, z: middleMcp.z - wrist.z };
  const v2 = { x: pinkyMcp.x - wrist.x, y: pinkyMcp.y - wrist.y, z: pinkyMcp.z - wrist.z };
  
  // Cross product to get normal vector
  return {
    x: v1.y * v2.z - v1.z * v2.y,
    y: v1.z * v2.x - v1.x * v2.z,
    z: v1.x * v2.y - v1.y * v2.x
  };
}

function calculateHandRotation(landmarks: HandLandmark[]): number {
  const wrist = landmarks[0];
  const middleMcp = landmarks[9];
  
  // Calculate angle of hand relative to vertical
  const dx = middleMcp.x - wrist.x;
  const dy = middleMcp.y - wrist.y;
  return Math.atan2(dx, dy) * (180 / Math.PI);
}

function calculateFingerSpread(landmarks: HandLandmark[]): number {
  const indexTip = landmarks[8];
  const middleTip = landmarks[12];
  const ringTip = landmarks[16];
  const pinkyTip = landmarks[20];
  
  // Calculate average distance between adjacent fingertips
  const spread1 = Math.sqrt(Math.pow(indexTip.x - middleTip.x, 2) + Math.pow(indexTip.y - middleTip.y, 2));
  const spread2 = Math.sqrt(Math.pow(middleTip.x - ringTip.x, 2) + Math.pow(middleTip.y - ringTip.y, 2));
  const spread3 = Math.sqrt(Math.pow(ringTip.x - pinkyTip.x, 2) + Math.pow(ringTip.y - pinkyTip.y, 2));
  
  return (spread1 + spread2 + spread3) / 3;
}

// Enhanced gesture recognition with precise detection for key signs
function analyzeGesture(landmarks: HandLandmark[], language: 'ASL' | 'BSL' | 'ISL'): GestureResult | null {
  if (!landmarks || landmarks.length < 21) return null;

  // Update motion history
  motionHistory.push([...landmarks]);
  if (motionHistory.length > maxMotionHistory) {
    motionHistory.shift();
  }

  // Calculate hand size for dynamic thresholds
  const wrist = landmarks[0];
  const middleTip = landmarks[12];
  const handSize = Math.sqrt(
    Math.pow(middleTip.x - wrist.x, 2) + 
    Math.pow(middleTip.y - wrist.y, 2) + 
    Math.pow(middleTip.z - wrist.z, 2)
  );
  const dynamicThreshold = handSize * 0.12; // Refined threshold

  // Get key landmark positions
  const thumbTip = landmarks[4];
  const thumbIP = landmarks[3];
  const thumbMCP = landmarks[2];
  const indexTip = landmarks[8];
  const indexPIP = landmarks[6];
  const indexMCP = landmarks[5];
  const middlePIP = landmarks[10];
  const middleMCP = landmarks[9];
  const ringTip = landmarks[16];
  const ringPIP = landmarks[14];
  const ringMCP = landmarks[13];
  const pinkyTip = landmarks[20];
  const pinkyPIP = landmarks[18];
  const pinkyMCP = landmarks[17];

  // Calculate finger extensions with refined thresholds
  const thumbExtended = thumbTip.y < thumbIP.y - dynamicThreshold;
  const indexExtended = indexTip.y < indexPIP.y - dynamicThreshold;
  const middleExtended = middleTip.y < middlePIP.y - dynamicThreshold;
  const ringExtended = ringTip.y < ringPIP.y - dynamicThreshold;
  const pinkyExtended = pinkyTip.y < pinkyPIP.y - dynamicThreshold;

  // Calculate finger curl ratios for precise detection
  const indexCurl = Math.abs(indexTip.y - indexMCP.y) / handSize;
  const middleCurl = Math.abs(middleTip.y - middleMCP.y) / handSize;
  const ringCurl = Math.abs(ringTip.y - ringMCP.y) / handSize;
  const pinkyCurl = Math.abs(pinkyTip.y - pinkyMCP.y) / handSize;

  // Hand orientation analysis
  const palmNormal = calculatePalmNormal(landmarks);
  const handRotation = calculateHandRotation(landmarks);
  const fingerSpread = calculateFingerSpread(landmarks);

  const extendedFingers = [indexExtended, middleExtended, ringExtended, pinkyExtended].filter(Boolean).length;
  const motionData = analyzeMotion(landmarks);

  // Check for palm orientation
  const palmFacingCamera = palmNormal.z > 0;
  const isHandUpright = Math.abs(handRotation) < 30;

  let gesture: string | null = null;
  let confidence = 0;

  // === PRECISE DETECTION FOR SIX KEY SIGNS ===

  // HELLO - Open hand with waving motion (side to side)
  if (extendedFingers >= 4 && palmFacingCamera && motionData) {
    const isWaving = motionData.direction === 'left' || motionData.direction === 'right';
    const hasWaveMotion = motionData.magnitude > 0.15;
    
    if (isWaving && hasWaveMotion) {
      gesture = 'Hello';
      confidence = 0.95;
    }
  }

  // GOODBYE - Open hand with waving motion (can be similar to hello but context dependent)
  if (!gesture && extendedFingers >= 4 && palmFacingCamera && motionData) {
    const isWaving = motionData.direction === 'left' || motionData.direction === 'right';
    const hasWaveMotion = motionData.magnitude > 0.15;
    const isFarewellWave = handRotation > 15; // Slightly different angle for goodbye
    
    if (isWaving && hasWaveMotion && isFarewellWave) {
      gesture = 'Goodbye';
      confidence = 0.93;
    }
  }

  // PLEASE - Circular motion on chest with flat hand
  if (!gesture && extendedFingers >= 3 && palmFacingCamera && motionData) {
    const isCircularMotion = motionData.magnitude > 0.1;
    const hasHandRotation = Math.abs(handRotation) > 20;
    
    if (isCircularMotion && hasHandRotation) {
      gesture = 'Please';
      confidence = 0.91;
    }
  }

  // THANK YOU - Hand from chin outward (forward motion)
  if (!gesture && extendedFingers >= 3 && palmFacingCamera && motionData) {
    const isForwardMotion = motionData.direction === 'right' || motionData.direction === 'left';
    const hasOutwardMovement = motionData.magnitude > 0.12;
    const handNearFace = wrist.y < 0.3; // Hand is in upper portion of frame
    
    if (isForwardMotion && hasOutwardMovement && handNearFace) {
      gesture = 'Thank You';
      confidence = 0.94;
    }
  }

  // YES - Fist nodding motion (up and down)
  if (!gesture && extendedFingers === 0 && !thumbExtended && motionData) {
    const isNodding = motionData.direction === 'up' || motionData.direction === 'down';
    const hasNoddingMotion = motionData.magnitude > 0.08;
    
    if (isNodding && hasNoddingMotion) {
      gesture = 'Yes';
      confidence = 0.92;
    }
  }

  // NO - Index finger snap/wag (side to side motion with index extended)
  if (!gesture && indexExtended && !middleExtended && !ringExtended && !pinkyExtended && motionData) {
    const isWagging = motionData.direction === 'left' || motionData.direction === 'right';
    const hasWaggingMotion = motionData.magnitude > 0.1;
    
    if (isWagging && hasWaggingMotion) {
      gesture = 'No';
      confidence = 0.93;
    }
  }

  // === FALLBACK TO STATIC GESTURES ===
  
  if (!gesture) {
    // Static Hello (open hand, no motion)
    if (extendedFingers >= 4 && palmFacingCamera && fingerSpread > 0.08) {
      gesture = 'Hello';
      confidence = 0.85;
    }
    // Static Thank You (C shape or open hand)
    else if (extendedFingers >= 3 && palmFacingCamera) {
      gesture = 'Thank You';
      confidence = 0.82;
    }
    // Static Yes (fist)
    else if (extendedFingers === 0 && !thumbExtended && palmFacingCamera) {
      gesture = 'Yes';
      confidence = 0.86;
    }
    // Static No (index finger pointing)
    else if (indexExtended && !middleExtended && !ringExtended && !pinkyExtended && isHandUpright) {
      gesture = 'No';
      confidence = 0.84;
    }
  }

  if (!gesture) return null;

  return {
    gesture,
    confidence,
    language,
  };
}

export function useGestureRecognition() {
  const [isProcessing, setIsProcessing] = useState(false);
  const [currentGesture, setCurrentGesture] = useState<GestureResult | null>(null);
  const [gestureHistory, setGestureHistory] = useState<GestureResult[]>([]);
  const [selectedLanguage, setSelectedLanguage] = useState<'ASL' | 'BSL' | 'ISL'>('ASL');
  const lastGestureRef = useRef<string | null>(null);
  const gestureCountRef = useRef(0);
  const confidenceThreshold = 0.75;
  const stableFramesRequired = 5;
  
  // Gesture smoothing variables
  const gestureBufferRef = useRef<GestureResult[]>([]);
  const maxBufferSize = 10;
  const smoothingWindowRef = useRef<number[]>([]);

  const processLandmarks = useCallback((landmarks: HandLandmark[]) => {
    setIsProcessing(true);
    
    const result = analyzeGesture(landmarks, selectedLanguage);
    
    if (result) {
      // Add to buffer for smoothing
      gestureBufferRef.current.push(result);
      if (gestureBufferRef.current.length > maxBufferSize) {
        gestureBufferRef.current.shift();
      }
      
      // Apply temporal smoothing
      const smoothedResult = applyTemporalSmoothing(gestureBufferRef.current);
      
      if (smoothedResult && smoothedResult.confidence >= confidenceThreshold) {
        // Enhanced stability check with confidence weighting
        if (smoothedResult.gesture === lastGestureRef.current) {
          // Weight confidence by consistency
          const confidenceWeight = Math.min(gestureCountRef.current / stableFramesRequired, 1);
          const adjustedConfidence = smoothedResult.confidence * (0.7 + 0.3 * confidenceWeight);
          
          gestureCountRef.current++;
          
          if (gestureCountRef.current >= stableFramesRequired) {
            setCurrentGesture({
              ...smoothedResult,
              confidence: adjustedConfidence
            });
            
            // Add to history if it's a new gesture
            setGestureHistory(prev => {
              const lastHistoryGesture = prev[prev.length - 1];
              if (!lastHistoryGesture || lastHistoryGesture.gesture !== smoothedResult.gesture) {
                return [...prev.slice(-19), smoothedResult]; // Keep last 20
              }
              return prev;
            });
          }
        } else {
          lastGestureRef.current = smoothedResult.gesture;
          gestureCountRef.current = 1;
        }
      } else {
        gestureCountRef.current = 0;
      }
    } else {
      // Clear buffer if no gesture detected
      if (gestureBufferRef.current.length > 0) {
        gestureBufferRef.current = [];
      }
      gestureCountRef.current = 0;
    }
    
    setIsProcessing(false);
  }, [selectedLanguage]);

  // Temporal smoothing function
  const applyTemporalSmoothing = (buffer: GestureResult[]): GestureResult | null => {
    if (buffer.length === 0) return null;
    
    // Count gesture frequencies in buffer
    const gestureCounts: { [key: string]: { count: number; totalConfidence: number } } = {};
    
    buffer.forEach(gesture => {
      if (!gestureCounts[gesture.gesture]) {
        gestureCounts[gesture.gesture] = { count: 0, totalConfidence: 0 };
      }
      gestureCounts[gesture.gesture].count++;
      gestureCounts[gesture.gesture].totalConfidence += gesture.confidence;
    });
    
    // Find most frequent gesture
    let bestGesture: string | null = null;
    let bestScore = 0;
    
    Object.entries(gestureCounts).forEach(([gesture, data]) => {
      // Score combines frequency and average confidence
      const avgConfidence = data.totalConfidence / data.count;
      const frequencyScore = data.count / buffer.length;
      const score = frequencyScore * 0.6 + avgConfidence * 0.4;
      
      if (score > bestScore) {
        bestScore = score;
        bestGesture = gesture;
      }
    });
    
    if (!bestGesture) return null;
    
    const gestureData = gestureCounts[bestGesture];
    return {
      gesture: bestGesture,
      confidence: gestureData.totalConfidence / gestureData.count,
      language: buffer[0].language,
    };
  };

  const clearHistory = useCallback(() => {
    setGestureHistory([]);
    setCurrentGesture(null);
    lastGestureRef.current = null;
    gestureCountRef.current = 0;
    gestureBufferRef.current = [];
    smoothingWindowRef.current = [];
  }, []);

  return {
    isProcessing,
    currentGesture,
    gestureHistory,
    selectedLanguage,
    setSelectedLanguage,
    processLandmarks,
    clearHistory,
    gestureDefinitions,
  };
}
