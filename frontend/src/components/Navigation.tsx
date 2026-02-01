import { useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { Hand, Menu, X, History, Camera } from 'lucide-react';
import { Button } from '@/components/ui/button';

interface NavigationProps {
  user: { name: string; email: string } | null;
  onLogout: () => void;
  onNavigate: (section: 'home' | 'recognition' | 'history') => void;
  currentSection: string;
}

export function Navigation({ user, onLogout, onNavigate, currentSection }: NavigationProps) {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  return (
    <header className="fixed top-0 left-0 right-0 z-50 glass border-b border-border/50">
      <div className="container px-4">
        <div className="flex items-center justify-between h-16">
          {/* Logo */}
          <button 
            onClick={() => onNavigate('home')}
            className="flex items-center gap-2 group"
          >
            <div className="w-10 h-10 rounded-xl gradient-primary flex items-center justify-center group-hover:scale-105 transition-transform">
              <Hand className="w-5 h-5 text-primary-foreground" />
            </div>
            <span className="font-display text-xl font-bold text-foreground hidden sm:block">
              SignLang<span className="text-primary">AI</span>
            </span>
          </button>

          {/* Desktop Navigation */}
          <nav className="hidden md:flex items-center gap-2">
            <Button
              variant={currentSection === 'home' ? 'secondary' : 'ghost'}
              size="sm"
              onClick={() => onNavigate('home')}
            >
              Home
            </Button>
            <Button
              variant={currentSection === 'recognition' ? 'secondary' : 'ghost'}
              size="sm"
              onClick={() => onNavigate('recognition')}
            >
              <Camera className="w-4 h-4 mr-1" />
              Recognition
            </Button>
            <Button
              variant={currentSection === 'history' ? 'secondary' : 'ghost'}
              size="sm"
              onClick={() => onNavigate('history')}
            >
              <History className="w-4 h-4 mr-1" />
              History
            </Button>
          </nav>

          {/* User section */}
          <div className="hidden md:flex items-center gap-3" />

          {/* Mobile menu button */}
          <Button
            variant="ghost"
            size="icon"
            className="md:hidden"
            onClick={() => setMobileMenuOpen(!mobileMenuOpen)}
          >
            {mobileMenuOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
          </Button>
        </div>
      </div>

      {/* Mobile menu */}
      <AnimatePresence>
        {mobileMenuOpen && (
          <motion.div
            initial={{ opacity: 0, height: 0 }}
            animate={{ opacity: 1, height: 'auto' }}
            exit={{ opacity: 0, height: 0 }}
            className="md:hidden glass border-t border-border/50"
          >
            <div className="container px-4 py-4 space-y-2">
              <Button
                variant={currentSection === 'home' ? 'secondary' : 'ghost'}
                className="w-full justify-start"
                onClick={() => { onNavigate('home'); setMobileMenuOpen(false); }}
              >
                Home
              </Button>
              <Button
                variant={currentSection === 'recognition' ? 'secondary' : 'ghost'}
                className="w-full justify-start"
                onClick={() => { onNavigate('recognition'); setMobileMenuOpen(false); }}
              >
                <Camera className="w-4 h-4 mr-2" />
                Recognition
              </Button>
              <Button
                variant={currentSection === 'history' ? 'secondary' : 'ghost'}
                className="w-full justify-start"
                onClick={() => { onNavigate('history'); setMobileMenuOpen(false); }}
              >
                <History className="w-4 h-4 mr-2" />
                History
              </Button>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </header>
  );
}
