import { useRef, useEffect, useState, useCallback } from 'react';
import { motion } from 'framer-motion';
import { Camera, CameraOff, Volume2, VolumeX, Trash2, Languages, Hand, Sparkles, AlertCircle, RefreshCw } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { useWebcam } from '@/hooks/useWebcam';
import { useGestureRecognition } from '@/hooks/useGestureRecognition';
import { useBackendRecognition } from '@/hooks/useBackendRecognition';
import { useTextToSpeech } from '@/hooks/useTextToSpeech';
import { useGestureHistory } from '@/hooks/useGestureHistory';
import { toast } from 'sonner';

interface RecognitionPanelProps {
  onGestureDetected?: (gesture: string, language: string) => void;
}

export function RecognitionPanel({ onGestureDetected }: RecognitionPanelProps) {
  const { videoRef, canvasRef, isReady, isLoading, error, startCamera, stopCamera } = useWebcam();
  const { 
    selectedLanguage, 
    setSelectedLanguage, 
    clearHistory: clearLocalHistory,
  } = useGestureRecognition();
  const { 
    currentPrediction: backendPrediction,
    predictionHistory: backendHistory,
    isProcessing: backendProcessing,
    backendError,
    isBackendAvailable,
    processFrame: processBackendFrame,
    clearHistory: clearBackendHistory,
    retryBackendConnection
  } = useBackendRecognition({ 
    selectedLanguage: selectedLanguage as 'ASL' | 'ISL' | 'BSL',
    onPrediction: (result) => {
      if (onGestureDetected) {
        onGestureDetected(result.gesture, result.language);
      }
    },
    onError: (error) => {
      toast.error(error);
    }
  });
  const { isEnabled: voiceEnabled, isSpeaking, speak, toggleEnabled: toggleVoice } = useTextToSpeech();
  const { addGesture, clearHistory: clearDbHistory } = useGestureHistory();
  
  const animationRef = useRef<number>();
  const lastSavedGestureRef = useRef<string | null>(null);
  const [handDetected, setHandDetected] = useState(false);

  // Process video frames for backend prediction
  const processFrameForBackend = useCallback(() => {
    const video = videoRef.current;
    
    if (video && isReady && video.readyState >= 2) {
      processBackendFrame(video);
    }

    animationRef.current = requestAnimationFrame(processFrameForBackend);
  }, [isReady, videoRef, processBackendFrame]);

  // Start frame processing when camera is ready
  useEffect(() => {
    if (isReady) {
      console.log('Starting backend frame processing...');
      processFrameForBackend();
    }
    return () => {
      if (animationRef.current) {
        cancelAnimationFrame(animationRef.current);
      }
    };
  }, [isReady, processFrameForBackend]);

  // Speak and save detected gesture
  useEffect(() => {
    const currentGesture = backendPrediction;
    
    if (currentGesture) {
      // Update hand detection state based on backend response
      if (currentGesture.gesture === "No Hand" || 
          currentGesture.gesture === "Detection Error" ||
          currentGesture.gesture === "Show Both Hands") {
        setHandDetected(false);
      } else {
        setHandDetected(true);
      }
      
      // Only speak and save if it's a new gesture (not a status message)
      if (lastSavedGestureRef.current !== currentGesture.gesture && 
          currentGesture.gesture !== "No Hand" && 
          currentGesture.gesture !== "Show Both Hands" && 
          currentGesture.gesture !== "Unknown" &&
          currentGesture.gesture !== "Detection Error") {
        lastSavedGestureRef.current = currentGesture.gesture;
        
        // Speak the gesture
        if (voiceEnabled) {
          speak(currentGesture.gesture);
        }
        
        // Save to database
        const validLanguage = currentGesture.language as 'ASL' | 'BSL' | 'ISL';
        if (['ASL', 'BSL', 'ISL'].includes(validLanguage)) {
          addGesture(
            currentGesture.gesture,  // detectedSign
            validLanguage,           // signLanguage
            currentGesture.gesture,  // englishText
            currentGesture.confidence // confidence
          );
        }
      }
    }
  }, [backendPrediction, voiceEnabled, speak, addGesture]);

  const handleClearHistory = () => {
    clearBackendHistory();
    clearDbHistory();
    lastSavedGestureRef.current = null;
  };

  const languages = [
    { value: 'ASL' as const, label: 'American (ASL)' },
    { value: 'ISL' as const, label: 'Indian (ISL)' },
    { value: 'BSL' as const, label: 'British (BSL)' },
  ];

  const currentHistory = backendHistory;
  const currentGesture = backendPrediction;
  const isCurrentlyProcessing = backendProcessing;

  return (
    <section className="py-12 bg-background">
      <div className="container px-4">
        <div className="max-w-6xl mx-auto">
          {/* Header */}
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            className="text-center mb-8"
          >
            <h2 className="font-display text-3xl md:text-4xl font-bold text-foreground mb-4">
              Sign Language Recognition
            </h2>
            <p className="text-muted-foreground max-w-2xl mx-auto">
              Position your hand in front of the camera. Make sign language gestures and watch them translate in real-time.
            </p>
          </motion.div>

          <div className="grid lg:grid-cols-3 gap-8">
            {/* Webcam Feed */}
            <motion.div
              initial={{ opacity: 0, x: -20 }}
              animate={{ opacity: 1, x: 0 }}
              transition={{ delay: 0.1 }}
              className="lg:col-span-2"
            >
              <div className="gradient-card rounded-2xl p-6 shadow-lg border border-border">
                {/* Language selector */}
                <div className="flex flex-wrap items-center gap-2 mb-4">
                  <div className="flex flex-wrap gap-2">
                    {languages.map((lang) => (
                      <Button
                        key={lang.value}
                        variant={selectedLanguage === lang.value ? 'default' : 'secondary'}
                        size="sm"
                        onClick={() => setSelectedLanguage(lang.value)}
                      >
                        <Languages className="w-4 h-4 mr-1" />
                        {lang.label}
                      </Button>
                    ))}
                  </div>
                  
                  <div className="flex items-center gap-2 ml-auto">
                    {isBackendAvailable === false && (
                      <Button
                        variant="outline"
                        size="sm"
                        onClick={retryBackendConnection}
                      >
                        <RefreshCw className="w-4 h-4" />
                      </Button>
                    )}
                  </div>
                </div>

                {/* Backend error display */}
                {backendError && (
                  <div className="mb-4 p-3 rounded-lg bg-destructive/10 border border-destructive/20">
                    <div className="flex items-center gap-2 text-destructive">
                      <AlertCircle className="w-4 h-4" />
                      <span className="text-sm font-medium">Backend Error</span>
                    </div>
                    <p className="text-xs text-destructive mt-1">{backendError}</p>
                  </div>
                )}

                {/* Video container */}
                <div className="relative webcam-container aspect-video bg-muted rounded-xl overflow-hidden">
                  <video
                    ref={videoRef}
                    className="w-full h-full object-cover transform scale-x-[-1]"
                    playsInline
                    muted
                    autoPlay
                  />
                  <canvas ref={canvasRef} className="hidden" />

                  {/* Overlay states */}
                  {!isReady && (
                    <div className="absolute inset-0 flex items-center justify-center bg-muted">
                      {isLoading ? (
                        <div className="text-center">
                          <div className="w-12 h-12 border-4 border-primary border-t-transparent rounded-full animate-spin mx-auto mb-4" />
                          <p className="text-muted-foreground">
                            Starting camera...
                          </p>
                          <p className="text-xs text-muted-foreground mt-2">This may take a few seconds</p>
                        </div>
                      ) : error ? (
                        <div className="text-center p-6">
                          <AlertCircle className="w-12 h-12 text-destructive mx-auto mb-4" />
                          <p className="text-destructive font-medium mb-2">Camera Access Issue</p>
                          <p className="text-muted-foreground text-sm mb-4 max-w-sm">{error}</p>
                          <Button onClick={startCamera}>
                            <RefreshCw className="w-4 h-4 mr-2" />
                            Try Again
                          </Button>
                        </div>
                      ) : (
                        <div className="text-center">
                          <Camera className="w-16 h-16 text-muted-foreground mx-auto mb-4" />
                          <p className="text-muted-foreground mb-4">Camera is off</p>
                          <Button 
                            variant="hero" 
                            onClick={startCamera}
                            disabled={isBackendAvailable === false}
                          >
                            <Camera className="w-5 h-5 mr-2" />
                            {isBackendAvailable === false ? 'Backend Offline' : 'Start Camera'}
                          </Button>
                        </div>
                      )}
                    </div>
                  )}

                  {/* Detection indicator */}
                  {isReady && (
                    <div className="absolute top-4 left-4 flex items-center gap-2">
                      <div className={`relative w-3 h-3 rounded-full ${handDetected ? 'bg-success' : 'bg-muted-foreground'}`}>
                        {handDetected && <div className="absolute inset-0 rounded-full bg-success detection-ring" />}
                      </div>
                      <span className="text-sm font-medium text-primary-foreground bg-foreground/80 px-2 py-1 rounded">
                        {handDetected ? 'Hand Detected' : 'No Hand'}
                      </span>
                    </div>
                  )}

                  {/* Processing indicator */}
                  {isReady && isCurrentlyProcessing && (
                    <div className="absolute top-4 right-4 flex items-center gap-2">
                      <div className="w-3 h-3 rounded-full bg-blue-500 animate-pulse" />
                      <span className="text-sm font-medium text-primary-foreground bg-foreground/80 px-2 py-1 rounded">
                        Processing...
                      </span>
                    </div>
                  )}
                  {/* Current gesture display */}
                  {isReady && currentGesture && (
                    <motion.div
                      initial={{ opacity: 0, scale: 0.9 }}
                      animate={{ opacity: 1, scale: 1 }}
                      className="absolute bottom-4 left-4 right-4"
                    >
                      <div className="glass rounded-xl p-4 flex items-center gap-4">
                        <div className={`w-12 h-12 rounded-lg flex items-center justify-center ${
                          currentGesture.gesture === "No Hand" || currentGesture.gesture === "Show Both Hands" 
                            ? 'bg-muted' 
                            : 'gradient-primary'
                        }`}>
                          {currentGesture.gesture === "No Hand" || currentGesture.gesture === "Show Both Hands" ? (
                            <Hand className="w-6 h-6 text-muted-foreground" />
                          ) : (
                            <Hand className="w-6 h-6 text-primary-foreground" />
                          )}
                        </div>
                        <div className="flex-1">
                          <p className="text-sm text-muted-foreground">
                            {currentGesture.gesture === "No Hand" ? "Status" :
                             currentGesture.gesture === "Show Both Hands" ? "Status" :
                             currentGesture.gesture === "Unknown" ? "Detection" :
                             "Detected Gesture"}
                          </p>
                          <p className="text-2xl font-display font-bold text-foreground">
                            {currentGesture.gesture === "No Hand" ? "No Hand Detected" :
                             currentGesture.gesture === "Show Both Hands" ? "Please Show Both Hands" :
                             currentGesture.gesture === "Unknown" ? "Unknown Gesture" :
                             currentGesture.gesture}
                          </p>
                        </div>
                        <div className="text-right">
                          <p className="text-sm text-muted-foreground">
                            {currentGesture.gesture === "No Hand" || currentGesture.gesture === "Show Both Hands" || currentGesture.gesture === "Unknown" 
                              ? "Status" 
                              : "Confidence"}
                          </p>
                          <p className={`text-lg font-semibold ${
                            currentGesture.gesture === "No Hand" || currentGesture.gesture === "Show Both Hands" 
                              ? 'text-muted-foreground' 
                              : currentGesture.gesture === "Unknown"
                              ? 'text-destructive'
                              : 'text-success'
                          }`}>
                            {currentGesture.gesture === "No Hand" || currentGesture.gesture === "Show Both Hands" || currentGesture.gesture === "Unknown"
                              ? "—" 
                              : `${Math.round(currentGesture.confidence * 100)}%`}
                          </p>
                        </div>
                      </div>
                    </motion.div>
                  )}
                </div>

                {/* Controls */}
                <div className="flex flex-wrap gap-3 mt-4">
                  <Button
                    variant={isReady ? 'destructive' : 'hero'}
                    onClick={isReady ? stopCamera : startCamera}
                    disabled={isLoading || (isBackendAvailable === false)}
                  >
                    {isReady ? <CameraOff className="w-5 h-5 mr-2" /> : <Camera className="w-5 h-5 mr-2" />}
                    {isReady ? 'Stop Camera' : 'Start Camera'}
                  </Button>
                  <Button
                    variant={voiceEnabled ? 'success' : 'secondary'}
                    onClick={toggleVoice}
                  >
                    {voiceEnabled ? <Volume2 className="w-5 h-5 mr-2" /> : <VolumeX className="w-5 h-5 mr-2" />}
                    Voice {voiceEnabled ? 'On' : 'Off'}
                    {isSpeaking && <Sparkles className="w-4 h-4 ml-1 animate-pulse" />}
                  </Button>
                  <Button variant="secondary" onClick={handleClearHistory}>
                    <Trash2 className="w-5 h-5 mr-2" />
                    Clear History
                  </Button>
                </div>
              </div>
            </motion.div>

            {/* Recognition Output */}
            <motion.div
              initial={{ opacity: 0, x: 20 }}
              animate={{ opacity: 1, x: 0 }}
              transition={{ delay: 0.2 }}
            >
              <div className="gradient-card rounded-2xl p-6 shadow-lg border border-border h-full">
                <h3 className="font-display text-xl font-semibold text-foreground mb-4 flex items-center gap-2">
                  <Sparkles className="w-5 h-5 text-primary" />
                  Recognition History
                </h3>

                <div className="space-y-3 max-h-[400px] overflow-y-auto">
                  {currentHistory.length === 0 ? (
                    <div className="text-center py-8">
                      <Hand className="w-12 h-12 text-muted-foreground mx-auto mb-3" />
                      <p className="text-muted-foreground">
                        No predictions yet. Start the camera and make a sign!
                      </p>
                    </div>
                  ) : (
                    currentHistory.slice().reverse().map((item, index) => (
                      <motion.div
                        key={index}
                        initial={{ opacity: 0, y: -10 }}
                        animate={{ opacity: 1, y: 0 }}
                        className="p-4 rounded-lg bg-muted/50 border border-border"
                      >
                        <div className="flex items-center justify-between">
                          <span className="font-display text-lg font-semibold text-foreground">
                            {item.gesture}
                          </span>
                          <span className="text-xs px-2 py-1 rounded-full bg-primary/10 text-primary font-medium">
                            {item.language}
                          </span>
                        </div>
                        <div className="flex items-center gap-2 mt-2 text-sm text-muted-foreground">
                          <div className="w-2 h-2 rounded-full bg-success" />
                          {Math.round(item.confidence * 100)}% confidence
                        </div>
                      </motion.div>
                    ))
                  )}
                </div>
              </div>
            </motion.div>
          </div>
        </div>
      </div>
    </section>
  );
}
