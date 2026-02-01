import { useState, useCallback, useRef, useEffect } from 'react';

interface SpeechState {
  isEnabled: boolean;
  isSpeaking: boolean;
  voice: SpeechSynthesisVoice | null;
  availableVoices: SpeechSynthesisVoice[];
}

export function useTextToSpeech() {
  const [state, setState] = useState<SpeechState>({
    isEnabled: true,
    isSpeaking: false,
    voice: null,
    availableVoices: [],
  });
  
  const lastSpokenRef = useRef<string>('');
  const utteranceRef = useRef<SpeechSynthesisUtterance | null>(null);

  // Load voices
  useEffect(() => {
    const loadVoices = () => {
      const voices = window.speechSynthesis.getVoices();
      const englishVoices = voices.filter(v => v.lang.startsWith('en'));
      
      // Prefer a neutral English voice
      const preferredVoice = englishVoices.find(v => 
        v.name.includes('Google') || v.name.includes('Samantha') || v.name.includes('Daniel')
      ) || englishVoices[0] || voices[0];
      
      setState(prev => ({
        ...prev,
        availableVoices: englishVoices.length > 0 ? englishVoices : voices,
        voice: preferredVoice || null,
      }));
    };

    loadVoices();
    window.speechSynthesis.onvoiceschanged = loadVoices;

    return () => {
      window.speechSynthesis.onvoiceschanged = null;
    };
  }, []);

  const speak = useCallback((text: string) => {
    if (!state.isEnabled || !text || text === lastSpokenRef.current) {
      return;
    }

    // Cancel any ongoing speech
    window.speechSynthesis.cancel();

    const utterance = new SpeechSynthesisUtterance(text);
    utterance.voice = state.voice;
    utterance.rate = 0.9;
    utterance.pitch = 1;
    utterance.volume = 1;

    utterance.onstart = () => {
      setState(prev => ({ ...prev, isSpeaking: true }));
    };

    utterance.onend = () => {
      setState(prev => ({ ...prev, isSpeaking: false }));
    };

    utterance.onerror = () => {
      setState(prev => ({ ...prev, isSpeaking: false }));
    };

    utteranceRef.current = utterance;
    lastSpokenRef.current = text;
    
    window.speechSynthesis.speak(utterance);
  }, [state.isEnabled, state.voice]);

  const stop = useCallback(() => {
    window.speechSynthesis.cancel();
    setState(prev => ({ ...prev, isSpeaking: false }));
  }, []);

  const toggleEnabled = useCallback(() => {
    setState(prev => {
      if (prev.isEnabled) {
        window.speechSynthesis.cancel();
      }
      return { ...prev, isEnabled: !prev.isEnabled, isSpeaking: false };
    });
  }, []);

  const setVoice = useCallback((voice: SpeechSynthesisVoice) => {
    setState(prev => ({ ...prev, voice }));
  }, []);

  const resetLastSpoken = useCallback(() => {
    lastSpokenRef.current = '';
  }, []);

  return {
    ...state,
    speak,
    stop,
    toggleEnabled,
    setVoice,
    resetLastSpoken,
  };
}
