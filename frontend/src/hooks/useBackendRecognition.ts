import { useState, useCallback, useRef, useEffect } from 'react';
import { signLanguageAPI, ApiError, PredictionResponse } from '@/lib/api';

interface BackendGestureResult {
  gesture: string;
  confidence: number;
  language: string;
  timestamp?: number;
}

interface UseBackendRecognitionProps {
  selectedLanguage: 'ASL' | 'ISL' | 'BSL';
  onPrediction?: (result: BackendGestureResult) => void;
  onError?: (error: string) => void;
}

export function useBackendRecognition({ 
  selectedLanguage, 
  onPrediction, 
  onError 
}: UseBackendRecognitionProps) {
  const [isProcessing, setIsProcessing] = useState(false);
  const [currentPrediction, setCurrentPrediction] = useState<BackendGestureResult | null>(null);
  const [predictionHistory, setPredictionHistory] = useState<BackendGestureResult[]>([]);
  const [backendError, setBackendError] = useState<string | null>(null);
  const [isBackendAvailable, setIsBackendAvailable] = useState<boolean | null>(null);
  
  const processingRef = useRef(false);
  const lastProcessTimeRef = useRef(0);
  const predictionBufferRef = useRef<BackendGestureResult[]>([]);
  const stablePredictionCountRef = useRef(0);
  const lastPredictionRef = useRef<string | null>(null);
  
  // Configuration - optimized for production
  const PROCESSING_INTERVAL = 200; // ms between predictions (faster for better responsiveness)
  const STABLE_FRAMES_REQUIRED = 3; // Require 3 consistent predictions for stability
  const CONFIDENCE_THRESHOLD = {
    'ASL': 0.80,
    'ISL': 0.75, 
    'BSL': 0.75
  };
  const MAX_HISTORY_SIZE = 20;

  // Check backend availability on mount
  useEffect(() => {
    const checkBackend = async () => {
      try {
        const available = await signLanguageAPI.healthCheck();
        setIsBackendAvailable(available);
        if (!available) {
          setBackendError('Backend server is not accessible');
        }
      } catch (error) {
        setIsBackendAvailable(false);
        setBackendError('Unable to connect to backend server');
      }
    };

    checkBackend();
  }, []);

  // Clear error when backend becomes available
  useEffect(() => {
    if (isBackendAvailable && backendError) {
      setBackendError(null);
    }
  }, [isBackendAvailable, backendError]);

  const processFrame = useCallback(async (videoElement: HTMLVideoElement): Promise<void> => {
    // Throttle processing
    const now = Date.now();
    if (processingRef.current || now - lastProcessTimeRef.current < PROCESSING_INTERVAL) {
      return;
    }

    // Check backend availability
    if (isBackendAvailable === false) {
      return;
    }

    processingRef.current = true;
    lastProcessTimeRef.current = now;
    setIsProcessing(true);
    setBackendError(null);

    try {
      // Capture frame from video
      const canvas = document.createElement('canvas');
      const context = canvas.getContext('2d');
      
      if (!context || !videoElement.videoWidth || !videoElement.videoHeight) {
        throw new Error('Invalid video element');
      }

      // Set canvas dimensions to match video
      canvas.width = videoElement.videoWidth;
      canvas.height = videoElement.videoHeight;

      // Draw current frame to canvas
      context.drawImage(videoElement, 0, 0, canvas.width, canvas.height);

      // Convert to base64
      const base64Image = canvas.toDataURL('image/jpeg', 0.8).split(',')[1];

      console.log('Sending frame to backend:', {
        videoWidth: videoElement.videoWidth,
        videoHeight: videoElement.videoHeight,
        base64Length: base64Image.length,
        selectedLanguage
      });

      // Send to backend
      const prediction: PredictionResponse = await signLanguageAPI.predictSign(
        base64Image, 
        selectedLanguage
      );

      console.log('Backend prediction:', prediction);

      // Convert to our format
      const result: BackendGestureResult = {
        gesture: prediction.prediction,
        confidence: prediction.confidence,
        language: prediction.language
      };

      // Apply frontend-side stabilization for better UX
      const threshold = CONFIDENCE_THRESHOLD[selectedLanguage] || 0.80;
      
      // Add to buffer for stabilization
      predictionBufferRef.current.push({
        ...result,
        timestamp: now
      });
      
      // Keep buffer size manageable
      if (predictionBufferRef.current.length > 10) {
        predictionBufferRef.current.shift();
      }
      
      // Check for stable predictions
      const recentPredictions = predictionBufferRef.current.slice(-STABLE_FRAMES_REQUIRED);
      const isStable = recentPredictions.length >= STABLE_FRAMES_REQUIRED &&
        recentPredictions.every(p => 
          p.gesture === result.gesture && 
          p.gesture !== 'Unknown' &&
          p.gesture !== 'No Hand' &&
          p.confidence >= threshold
        );
      
      // Update current prediction immediately for real-time feedback
      setCurrentPrediction(result);
      
      // Only update history and notify if it's a new, stable prediction
      if (isStable && result.gesture !== lastPredictionRef.current) {
        console.log('New stable prediction detected:', result.gesture, 'with confidence:', result.confidence);
        lastPredictionRef.current = result.gesture;
        
        // Add to history (skip status messages like "No Hand", "Show Both Hands")
        if (result.gesture !== "No Hand" && 
            result.gesture !== "Show Both Hands" && 
            result.gesture !== "Unknown" &&
            result.gesture !== "Detection Error") {
          setPredictionHistory(prev => {
            const newHistory = [...prev, result];
            return newHistory.slice(-MAX_HISTORY_SIZE);
          });

          // Notify parent
          onPrediction?.(result);
        }
      }

    } catch (error) {
      console.error('Backend prediction error:', error);
      
      let errorMessage = 'An error occurred during prediction';
      if (error instanceof ApiError) {
        errorMessage = error.message;
      }
      
      setBackendError(errorMessage);
      onError?.(errorMessage);
      
    } finally {
      processingRef.current = false;
      setIsProcessing(false);
    }
  }, [selectedLanguage, isBackendAvailable, onPrediction, onError]);

  const clearHistory = useCallback(() => {
    setPredictionHistory([]);
    setCurrentPrediction(null);
    predictionBufferRef.current = [];
    lastPredictionRef.current = null;
    stablePredictionCountRef.current = 0;
    setBackendError(null);
    setIsProcessing(false);
  }, []);

  const retryBackendConnection = useCallback(async () => {
    setIsBackendAvailable(null);
    setBackendError(null);
    
    try {
      const available = await signLanguageAPI.healthCheck();
      setIsBackendAvailable(available);
      if (!available) {
        setBackendError('Backend server is still not accessible');
      }
    } catch (error) {
      setIsBackendAvailable(false);
      setBackendError('Failed to reconnect to backend server');
    }
  }, []);

  return {
    isProcessing,
    currentPrediction,
    predictionHistory,
    backendError,
    isBackendAvailable,
    processFrame,
    clearHistory,
    retryBackendConnection
  };
}
