import { useCallback, useEffect, useState } from 'react';
import type { StructurePayload } from '../types/terminal';

const STORAGE_KEY = 'spx_architect_watchlist_v5';

export function useWatchlist() {
  const [watchlist, setWatchlist] = useState<StructurePayload[]>(() => {
    try {
      const raw = window.localStorage.getItem(STORAGE_KEY);
      if (!raw) return [];
      const parsed = JSON.parse(raw);
      return Array.isArray(parsed) ? parsed : [];
    } catch {
      return [];
    }
  });

  useEffect(() => {
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(watchlist));
    } catch {
      // ignore storage quota errors
    }
  }, [watchlist]);

  const isStarred = useCallback(
    (id: string) => watchlist.some((s) => s.id === id),
    [watchlist]
  );

  const toggleStar = useCallback((structure: StructurePayload) => {
    setWatchlist((prev) => {
      if (prev.some((s) => s.id === structure.id)) {
        return prev.filter((s) => s.id !== structure.id);
      }
      return [structure, ...prev];
    });
  }, []);

  return { watchlist, isStarred, toggleStar };
}
