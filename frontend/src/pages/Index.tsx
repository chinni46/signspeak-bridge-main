import { useState, useCallback } from 'react';
import { Toaster } from '@/components/ui/sonner';
import { Navigation } from '@/components/Navigation';
import { HeroSection } from '@/components/HeroSection';
import { RecognitionPanel } from '@/components/RecognitionPanel';
import { HistoryDashboard } from '@/components/HistoryDashboard';
import { Footer } from '@/components/Footer';
import { useGestureHistory } from '@/hooks/useGestureHistory';

const Index = () => {
  const { history, clearHistory } = useGestureHistory();
  const [currentSection, setCurrentSection] = useState<'home' | 'recognition' | 'history'>('home');

  const handleNavigate = (section: 'home' | 'recognition' | 'history') => {
    setCurrentSection(section);
  };

  const handleGestureDetected = useCallback((gesture: string, language: string) => {
    // Gesture is automatically saved by the RecognitionPanel
    console.log('Gesture detected:', gesture, language);
  }, []);

  const handleClearHistory = () => {
    clearHistory();
  };

  // Transform database history to match component interface
  const transformedHistory = history.map(item => ({
    id: item.id,
    gesture: item.detected_sign,
    language: item.sign_language,
    text: item.english_text,
    timestamp: new Date(item.created_at),
  }));

  return (
    <div className="min-h-screen flex flex-col bg-background">
      <Toaster position="top-center" richColors />
      
      <Navigation
        user={null}
        onLogout={() => {}}
        onNavigate={handleNavigate}
        currentSection={currentSection}
      />

      <main className="flex-1 pt-16">
        {currentSection === 'home' && (
          <HeroSection onGetStarted={() => {
            setCurrentSection('recognition');
          }} />
        )}

        {currentSection === 'recognition' && (
          <RecognitionPanel onGestureDetected={handleGestureDetected} />
        )}

        {currentSection === 'history' && (
          <HistoryDashboard history={transformedHistory} onClearHistory={handleClearHistory} />
        )}
      </main>

      <Footer />
    </div>
  );
};

export default Index;
