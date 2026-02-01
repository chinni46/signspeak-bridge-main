import { motion } from 'framer-motion';
import { Hand, Github, Twitter, Linkedin, Heart } from 'lucide-react';

export function Footer() {
  return (
    <footer className="gradient-hero py-12 mt-auto">
      <div className="container px-4">
        <div className="max-w-6xl mx-auto">
          <div className="grid md:grid-cols-4 gap-8 mb-8">
            {/* Brand */}
            <div className="md:col-span-2">
              <div className="flex items-center gap-2 mb-4">
                <div className="w-10 h-10 rounded-xl gradient-primary flex items-center justify-center">
                  <Hand className="w-5 h-5 text-primary-foreground" />
                </div>
                <span className="font-display text-xl font-bold text-primary-foreground">
                  SignLang<span className="text-primary-glow">AI</span>
                </span>
              </div>
              <p className="text-primary-foreground/60 max-w-sm">
                Real-time sign language recognition system supporting multiple languages. 
                Breaking barriers in communication with AI-powered gesture detection.
              </p>
            </div>

            {/* Quick Links */}
            <div>
              <h4 className="font-display font-semibold text-primary-foreground mb-4">Features</h4>
              <ul className="space-y-2 text-primary-foreground/60">
                <li><a href="#" className="hover:text-primary-foreground transition-colors">Real-time Detection</a></li>
                <li><a href="#" className="hover:text-primary-foreground transition-colors">Multi-language Support</a></li>
                <li><a href="#" className="hover:text-primary-foreground transition-colors">Voice Output</a></li>
                <li><a href="#" className="hover:text-primary-foreground transition-colors">History Dashboard</a></li>
              </ul>
            </div>

            {/* Languages */}
            <div>
              <h4 className="font-display font-semibold text-primary-foreground mb-4">Supported Languages</h4>
              <ul className="space-y-2 text-primary-foreground/60">
                <li>American Sign Language (ASL)</li>
                <li>British Sign Language (BSL)</li>
                <li>Indian Sign Language (ISL)</li>
                <li>More coming soon...</li>
              </ul>
            </div>
          </div>

          {/* Bottom bar */}
          <div className="pt-8 border-t border-primary-foreground/10 flex flex-col md:flex-row items-center justify-between gap-4">
            <p className="text-primary-foreground/50 text-sm flex items-center gap-1">
              Made with <Heart className="w-4 h-4 text-destructive fill-current" /> for accessibility
            </p>
            
            <div className="flex items-center gap-4">
              <a href="#" className="text-primary-foreground/50 hover:text-primary-foreground transition-colors">
                <Github className="w-5 h-5" />
              </a>
              <a href="#" className="text-primary-foreground/50 hover:text-primary-foreground transition-colors">
                <Twitter className="w-5 h-5" />
              </a>
              <a href="#" className="text-primary-foreground/50 hover:text-primary-foreground transition-colors">
                <Linkedin className="w-5 h-5" />
              </a>
            </div>
          </div>
        </div>
      </div>
    </footer>
  );
}
