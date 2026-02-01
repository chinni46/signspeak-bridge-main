import { useState } from 'react';
import { motion } from 'framer-motion';
import { Calendar, Languages, Search, Trash2, Download, Clock, Hand } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';

interface HistoryItem {
  id: string;
  gesture: string;
  language: string;
  text: string;
  timestamp: Date;
}

interface HistoryDashboardProps {
  history: HistoryItem[];
  onClearHistory: () => void;
}

export function HistoryDashboard({ history, onClearHistory }: HistoryDashboardProps) {
  const [searchTerm, setSearchTerm] = useState('');
  const [languageFilter, setLanguageFilter] = useState<string>('all');
  const [dateFilter, setDateFilter] = useState<string>('all');

  const languages = ['all', 'ASL', 'BSL', 'ISL'];
  const dateFilters = [
    { value: 'all', label: 'All Time' },
    { value: 'today', label: 'Today' },
    { value: 'week', label: 'This Week' },
    { value: 'month', label: 'This Month' },
  ];

  const filteredHistory = history.filter(item => {
    const matchesSearch = item.gesture.toLowerCase().includes(searchTerm.toLowerCase()) ||
                         item.text.toLowerCase().includes(searchTerm.toLowerCase());
    const matchesLanguage = languageFilter === 'all' || item.language === languageFilter;
    
    let matchesDate = true;
    if (dateFilter !== 'all') {
      const now = new Date();
      const itemDate = new Date(item.timestamp);
      
      if (dateFilter === 'today') {
        matchesDate = itemDate.toDateString() === now.toDateString();
      } else if (dateFilter === 'week') {
        const weekAgo = new Date(now.getTime() - 7 * 24 * 60 * 60 * 1000);
        matchesDate = itemDate >= weekAgo;
      } else if (dateFilter === 'month') {
        const monthAgo = new Date(now.getTime() - 30 * 24 * 60 * 60 * 1000);
        matchesDate = itemDate >= monthAgo;
      }
    }
    
    return matchesSearch && matchesLanguage && matchesDate;
  });

  const exportHistory = () => {
    const csv = [
      ['Gesture', 'Language', 'English Text', 'Timestamp'],
      ...filteredHistory.map(item => [
        item.gesture,
        item.language,
        item.text,
        item.timestamp.toISOString(),
      ]),
    ].map(row => row.join(',')).join('\n');

    const blob = new Blob([csv], { type: 'text/csv' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'gesture-history.csv';
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <section className="py-12 bg-background min-h-screen">
      <div className="container px-4">
        <div className="max-w-5xl mx-auto">
          {/* Header */}
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            className="mb-8"
          >
            <h2 className="font-display text-3xl md:text-4xl font-bold text-foreground mb-4">
              Recognition History
            </h2>
            <p className="text-muted-foreground">
              View and manage your gesture recognition history. Filter by date or language.
            </p>
          </motion.div>

          {/* Filters */}
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.1 }}
            className="gradient-card rounded-2xl p-6 shadow-lg border border-border mb-6"
          >
            <div className="flex flex-col md:flex-row gap-4">
              {/* Search */}
              <div className="flex-1 relative">
                <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-5 h-5 text-muted-foreground" />
                <Input
                  placeholder="Search gestures..."
                  className="pl-10 h-11"
                  value={searchTerm}
                  onChange={(e) => setSearchTerm(e.target.value)}
                />
              </div>

              {/* Language filter */}
              <div className="flex gap-2">
                {languages.map(lang => (
                  <Button
                    key={lang}
                    variant={languageFilter === lang ? 'default' : 'secondary'}
                    size="sm"
                    onClick={() => setLanguageFilter(lang)}
                  >
                    {lang === 'all' ? 'All' : lang}
                  </Button>
                ))}
              </div>

              {/* Date filter */}
              <div className="flex gap-2">
                {dateFilters.map(filter => (
                  <Button
                    key={filter.value}
                    variant={dateFilter === filter.value ? 'default' : 'secondary'}
                    size="sm"
                    onClick={() => setDateFilter(filter.value)}
                  >
                    <Calendar className="w-4 h-4 mr-1" />
                    {filter.label}
                  </Button>
                ))}
              </div>
            </div>

            {/* Actions */}
            <div className="flex gap-3 mt-4 pt-4 border-t border-border">
              <Button variant="secondary" onClick={exportHistory} disabled={filteredHistory.length === 0}>
                <Download className="w-4 h-4 mr-2" />
                Export CSV
              </Button>
              <Button variant="destructive" onClick={onClearHistory} disabled={history.length === 0}>
                <Trash2 className="w-4 h-4 mr-2" />
                Clear All
              </Button>
            </div>
          </motion.div>

          {/* History List */}
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.2 }}
            className="space-y-4"
          >
            {filteredHistory.length === 0 ? (
              <div className="gradient-card rounded-2xl p-12 text-center border border-border">
                <Hand className="w-16 h-16 text-muted-foreground mx-auto mb-4" />
                <h3 className="font-display text-xl font-semibold text-foreground mb-2">
                  No History Found
                </h3>
                <p className="text-muted-foreground">
                  {history.length === 0
                    ? 'Start recognizing gestures to build your history.'
                    : 'No results match your current filters.'}
                </p>
              </div>
            ) : (
              filteredHistory.map((item, index) => (
                <motion.div
                  key={item.id}
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ delay: index * 0.05 }}
                  className="gradient-card rounded-xl p-5 border border-border hover:shadow-md transition-shadow"
                >
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-4">
                      <div className="w-12 h-12 rounded-lg gradient-primary flex items-center justify-center">
                        <Hand className="w-6 h-6 text-primary-foreground" />
                      </div>
                      <div>
                        <h4 className="font-display text-lg font-semibold text-foreground">
                          {item.gesture}
                        </h4>
                        <p className="text-muted-foreground text-sm">{item.text}</p>
                      </div>
                    </div>
                    <div className="text-right">
                      <span className="inline-block px-2 py-1 rounded-full bg-primary/10 text-primary text-xs font-medium mb-1">
                        {item.language}
                      </span>
                      <p className="text-xs text-muted-foreground flex items-center gap-1">
                        <Clock className="w-3 h-3" />
                        {item.timestamp.toLocaleString()}
                      </p>
                    </div>
                  </div>
                </motion.div>
              ))
            )}
          </motion.div>

          {/* Stats */}
          {history.length > 0 && (
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              transition={{ delay: 0.3 }}
              className="mt-8 grid grid-cols-2 md:grid-cols-4 gap-4"
            >
              {[
                { label: 'Total Gestures', value: history.length },
                { label: 'ASL', value: history.filter(h => h.language === 'ASL').length },
                { label: 'BSL', value: history.filter(h => h.language === 'BSL').length },
                { label: 'ISL', value: history.filter(h => h.language === 'ISL').length },
              ].map(stat => (
                <div key={stat.label} className="gradient-card rounded-xl p-4 text-center border border-border">
                  <p className="text-3xl font-display font-bold text-foreground">{stat.value}</p>
                  <p className="text-sm text-muted-foreground">{stat.label}</p>
                </div>
              ))}
            </motion.div>
          )}
        </div>
      </div>
    </section>
  );
}
