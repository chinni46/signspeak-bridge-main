import { useState, useCallback, useEffect } from 'react';
import { toast } from 'sonner';

export interface GestureHistoryItem {
  id: string;
  detected_sign: string;
  sign_language: string;
  english_text: string;
  confidence: number | null;
  created_at: string;
}

const STORAGE_KEY = 'signspeak.gesture_history';

const readFromStorage = (): GestureHistoryItem[] => {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? (parsed as GestureHistoryItem[]) : [];
  } catch {
    return [];
  }
};

const writeToStorage = (items: GestureHistoryItem[]) => {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(items));
};

export function useGestureHistory() {
  const [history, setHistory] = useState<GestureHistoryItem[]>([]);
  const [isLoading, setIsLoading] = useState(false);

  const fetchHistory = useCallback(async () => {
    setIsLoading(true);
    try {
      const items = readFromStorage();
      setHistory(items);
    } catch (error) {
      console.error('Error fetching history:', error);
      toast.error('Failed to load gesture history');
    } finally {
      setIsLoading(false);
    }
  }, []);

  const addGesture = useCallback(async (
    detectedSign: string,
    signLanguage: 'ASL' | 'BSL' | 'ISL',
    englishText: string,
    confidence?: number
  ) => {
    try {
      const newItem: GestureHistoryItem = {
        id: crypto.randomUUID(),
        detected_sign: detectedSign,
        sign_language: signLanguage,
        english_text: englishText,
        confidence: confidence ?? null,
        created_at: new Date().toISOString(),
      };

      setHistory((prev) => {
        const next = [newItem, ...prev].slice(0, 100);
        writeToStorage(next);
        return next;
      });
    } catch (error) {
      console.error('Error saving gesture:', error);
    }
  }, []);

  const clearHistory = useCallback(async () => {
    try {
      setHistory([]);
      writeToStorage([]);
      toast.success('History cleared');
    } catch (error) {
      console.error('Error clearing history:', error);
      toast.error('Failed to clear history');
    }
  }, []);

  useEffect(() => {
    fetchHistory();
  }, [fetchHistory]);

  return {
    history,
    isLoading,
    addGesture,
    clearHistory,
    refreshHistory: fetchHistory,
  };
}
