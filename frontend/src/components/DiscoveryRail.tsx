import React, { useMemo, useRef, useState } from 'react';
import { ChevronLeft, ChevronRight, Pin, Star } from 'lucide-react';
import type { StructurePayload } from '../types/terminal';
import { SegmentedPill } from './SegmentedPill';

export type RailFilter = 'all' | 'strict' | 'starred';
export type RailSort = 'j' | 'ev_roc_pct' | 'win_prob_pct' | 'ret_on_bpr_pct' | 'bpr_asc' | 'plateau' | 'theta_bpr';

interface DiscoveryRailProps {
  structures: StructurePayload[];
  watchlist: StructurePayload[];
  selectedId: string | null;
  pinnedGhostId: string | null;
  isStarred: (id: string) => boolean;
  onSelect: (s: StructurePayload) => void;
  onToggleStar: (s: StructurePayload) => void;
  onTogglePinGhost: (s: StructurePayload) => void;
  collapsed: boolean;
  onToggleCollapse: () => void;
}

const CARD_HEIGHT = 64;
const CARD_GAP = 6;
const PITCH = CARD_HEIGHT + CARD_GAP;

function formatExpLabel(win: string[]): string {
  return win
    .map((iso) => {
      const parts = iso.split('-');
      if (parts.length !== 3) return iso;
      const d = new Date(Number(parts[0]), Number(parts[1]) - 1, Number(parts[2]));
      return d.toLocaleDateString('en-US', { month: 'short', day: 'numeric' });
    })
    .join(' / ');
}

function fmtSignedPct(v: number): string {
  const abs = Math.abs(v).toFixed(1);
  if (v < -1e-6) return `\u2212${abs}%`;
  if (v > 1e-6) return `+${abs}%`;
  return `${abs}%`;
}

export const DiscoveryRail: React.FC<DiscoveryRailProps> = ({
  structures,
  watchlist,
  selectedId,
  pinnedGhostId,
  isStarred,
  onSelect,
  onToggleStar,
  onTogglePinGhost,
  collapsed,
  onToggleCollapse,
}) => {
  const [filter, setFilter] = useState<RailFilter>('all');
  const [sortBy, setSortBy] = useState<RailSort>('j');
  const [groupSimilar, setGroupSimilar] = useState(false);
  const [scrollTop, setScrollTop] = useState(0);
  const [viewportH, setViewportH] = useState(600);
  const [frozenOrder, setFrozenOrder] = useState<StructurePayload[] | null>(null);
  const isHoveredRef = useRef(false);
  const listRef = useRef<HTMLDivElement | null>(null);

  const computedList = useMemo(() => {
    let base: StructurePayload[] =
      filter === 'starred'
        ? watchlist
        : filter === 'strict'
        ? structures.filter((s) => (s.relaxations ?? []).length === 0)
        : structures;

    const sorted = [...base].sort((a, b) => {
      if (sortBy === 'ev_roc_pct') return (b.metrics.ev_roc_pct ?? -999) - (a.metrics.ev_roc_pct ?? -999);
      if (sortBy === 'win_prob_pct') return (b.metrics.win_prob_pct ?? -1) - (a.metrics.win_prob_pct ?? -1);
      if (sortBy === 'ret_on_bpr_pct') return b.metrics.ret_on_bpr_pct - a.metrics.ret_on_bpr_pct;
      if (sortBy === 'bpr_asc') return a.metrics.bpr - b.metrics.bpr;
      if (sortBy === 'plateau') {
        const pa = Math.min(a.metrics.plateau_sd.down, a.metrics.plateau_sd.up);
        const pb = Math.min(b.metrics.plateau_sd.down, b.metrics.plateau_sd.up);
        return pb - pa;
      }
      if (sortBy === 'theta_bpr') {
        return b.metrics.theta_over_bpr_pct - a.metrics.theta_over_bpr_pct;
      }
      return b.metrics.j - a.metrics.j;
    });

    if (!groupSimilar) return sorted;
    const seenGroups = new Set<string>();
    const deduped: StructurePayload[] = [];
    for (const item of sorted) {
      if (seenGroups.has(item.payoff_group_id)) continue;
      seenGroups.add(item.payoff_group_id);
      deduped.push(item);
    }
    return deduped;
  }, [filter, groupSimilar, sortBy, structures, watchlist]);

  const activeList = frozenOrder ?? computedList;

  const startIdx = Math.max(0, Math.floor(scrollTop / PITCH) - 8);
  const endIdx = Math.min(
    activeList.length,
    Math.ceil((scrollTop + viewportH) / PITCH) + 8
  );
  const visibleItems = activeList.slice(startIdx, endIdx);

  if (collapsed) {
    return (
      <aside className="glass-panel flex w-10 shrink-0 flex-col items-center py-3">
        <button
          type="button"
          onClick={onToggleCollapse}
          aria-label="Expand discovery rail"
          className="glass-btn !h-7 !w-7 !p-0"
        >
          <ChevronRight className="h-4 w-4" />
        </button>
        <span className="num mt-4 text-[11px] text-[#A1A9B8] [writing-mode:vertical-rl]">
          Discoveries ({activeList.length})
        </span>
      </aside>
    );
  }

  return (
    <aside className="glass-panel flex w-[340px] shrink-0 flex-col overflow-hidden p-3">
      {/* Header row */}
      <div className="mb-2 flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="text-[13px] font-semibold text-[#F2F4F8]">
            Discoveries (<span className="num">{activeList.length}</span>)
          </span>
        </div>
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => setGroupSimilar((g) => !g)}
            aria-pressed={groupSimilar}
            className={`glass-btn !h-6 !px-2 text-[11px] ${
              groupSimilar ? 'border-[#60B4FF]/40 bg-[#60B4FF]/15 text-[#60B4FF]' : ''
            }`}
          >
            Group
          </button>
          <button
            type="button"
            onClick={onToggleCollapse}
            aria-label="Collapse discovery rail"
            className="glass-btn !h-6 !w-6 !p-0"
          >
            <ChevronLeft className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Filter segmented pill */}
      <div className="mb-2 flex items-center justify-between gap-2">
        <SegmentedPill<RailFilter>
          value={filter}
          onChange={(v) => {
            setFrozenOrder(null);
            setFilter(v);
          }}
          options={[
            { value: 'all', label: 'All' },
            { value: 'strict', label: 'Strict' },
            { value: 'starred', label: '★ Starred' },
          ]}
        />

        <select
          aria-label="Sort discoveries"
          value={sortBy}
          onChange={(e) => {
            setFrozenOrder(null);
            setSortBy(e.target.value as RailSort);
          }}
          className="h-6 rounded-full border border-white/10 bg-white/[0.05] px-2 text-[11px] text-[#A1A9B8]"
        >
          <option value="j" className="bg-[#121419]">Score</option>
          <option value="ev_roc_pct" className="bg-[#121419]">EV / BPR</option>
          <option value="win_prob_pct" className="bg-[#121419]">Win rate</option>
          <option value="ret_on_bpr_pct" className="bg-[#121419]">Return on BPR</option>
          <option value="bpr_asc" className="bg-[#121419]">BPR low→high</option>
          <option value="plateau" className="bg-[#121419]">Plateau</option>
          <option value="theta_bpr" className="bg-[#121419]">Theta/BPR</option>
        </select>
      </div>

      {/* Virtualized list with hover-freeze lock */}
      <div
        ref={listRef}
        tabIndex={0}
        onPointerEnter={() => {
          isHoveredRef.current = true;
          setFrozenOrder(computedList);
        }}
        onPointerLeave={() => {
          isHoveredRef.current = false;
          setFrozenOrder(null);
        }}
        onScroll={(e) => {
          const target = e.currentTarget;
          setScrollTop(target.scrollTop);
          if (target.clientHeight > 0) setViewportH(target.clientHeight);
        }}
        onKeyDown={(e) => {
          if (activeList.length === 0) return;
          const idx = activeList.findIndex((s) => s.id === selectedId);
          if (e.key === 'ArrowDown') {
            e.preventDefault();
            const next = activeList[Math.min(activeList.length - 1, idx + 1)];
            if (next) onSelect(next);
          } else if (e.key === 'ArrowUp') {
            e.preventDefault();
            const prev = activeList[Math.max(0, idx - 1)];
            if (prev) onSelect(prev);
          } else if (e.key === 'Enter' && idx >= 0) {
            onSelect(activeList[idx]);
          }
        }}
        className="relative flex-1 overflow-y-auto pr-0.5 outline-none"
      >
        {activeList.length === 0 ? (
          <div className="flex h-full flex-col items-center justify-center px-4 text-center text-[12px] text-[#6E7687]">
            <p>Press Discover to scan the full chain</p>
          </div>
        ) : (
          <div
            className="relative w-full"
            style={{ height: `${activeList.length * PITCH}px` }}
          >
            {visibleItems.map((item, relIdx) => {
              const absIdx = startIdx + relIdx;
              const isSel = item.id === selectedId;
              const isPinned = item.id === pinnedGhostId;
              const starred = isStarred(item.id);
              const minPlateau = Math.min(
                item.metrics.plateau_sd.down,
                item.metrics.plateau_sd.up
              );
              const rocRatio = Math.max(
                0,
                Math.min(1, item.metrics.ret_on_bpr_pct / 40.0)
              );

              return (
                <div
                  key={item.id}
                  data-selected={isSel ? 'true' : 'false'}
                  onClick={() => onSelect(item)}
                  onPointerMove={(e) => {
                    const rect = e.currentTarget.getBoundingClientRect();
                    e.currentTarget.style.setProperty(
                      '--mx',
                      `${e.clientX - rect.left}px`
                    );
                    e.currentTarget.style.setProperty(
                      '--my',
                      `${e.clientY - rect.top}px`
                    );
                  }}
                  className="glass-card animate-card-enter absolute left-0 right-0 flex h-[64px] cursor-pointer flex-col justify-between px-3 py-2"
                  style={{ top: `${absIdx * PITCH}px` }}
                >
                  {/* Line 1 */}
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-1.5 min-w-0">
                      <span className="truncate text-[12px] font-medium text-[#F2F4F8]">
                        {formatExpLabel(item.window)}
                      </span>
                      <span className="num rounded-full bg-white/8 px-1.5 py-0.5 text-[10px] text-[#A1A9B8]">
                        {item.best_hold_days}d
                      </span>
                      <span
                        title={`Proof: ${item.proof}`}
                        className={`h-1.5 w-1.5 rounded-full ${
                          item.proof === 'optimal' ? 'bg-[#2EE59D]' : 'bg-[#F2B84B]'
                        }`}
                      />
                    </div>
                    <div
                      className="flex items-center gap-1"
                      onClick={(e) => e.stopPropagation()}
                    >
                      <button
                        type="button"
                        onClick={() => onToggleStar(item)}
                        aria-label="Star structure"
                        className={`rounded p-0.5 transition-colors cursor-pointer ${
                          starred
                            ? 'text-[#F2B84B]'
                            : 'text-[#6E7687] hover:text-[#F2F4F8]'
                        }`}
                      >
                        <Star className="h-3.5 w-3.5" fill={starred ? 'currentColor' : 'none'} />
                      </button>
                      <button
                        type="button"
                        onClick={() => onTogglePinGhost(item)}
                        aria-label="Pin ghost overlay"
                        className={`rounded p-0.5 transition-colors cursor-pointer ${
                          isPinned
                            ? 'text-[#60B4FF]'
                            : 'text-[#6E7687] hover:text-[#F2F4F8]'
                        }`}
                      >
                        <Pin className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>

                  {/* Line 2 */}
                  <div className="flex items-center justify-between gap-2 text-[11.5px]">
                    <div className="flex items-center gap-2 text-[#A1A9B8]">
                      <span className="num">
                        BPR ${Math.round(item.metrics.bpr).toLocaleString('en-US')}
                      </span>
                      <span className="num text-[#F2B84B]">±{minPlateau.toFixed(1)}σ</span>
                      {typeof item.metrics.win_prob_pct === 'number' && (
                        <span className="num text-[#60B4FF]">{Math.round(item.metrics.win_prob_pct)}%W</span>
                      )}
                      {(item.relaxations ?? []).length > 0 && (
                        <span
                          title={(item.relaxations ?? [])
                            .map((r) => `${r.constraint}: ${r.from} → ${r.to}`)
                            .join('; ')}
                          className="rounded bg-[#F2B84B]/15 px-1.5 py-0.2 text-[10px] text-[#F2B84B]"
                        >
                          Relaxed
                        </span>
                      )}
                    </div>
                    <span
                      className={`num font-semibold ${
                        item.metrics.ret_on_bpr_pct >= 0
                          ? 'text-[#2EE59D]'
                          : 'text-[#FF5D6C]'
                      }`}
                    >
                      {fmtSignedPct(item.metrics.ret_on_bpr_pct)}
                    </span>
                  </div>

                  {/* Bottom Polymarket ROC micro-bar */}
                  <div className="absolute bottom-0 left-0 right-0 h-[2px] bg-white/5">
                    <div
                      className="h-full bg-[#2EE59D]/70"
                      style={{ width: `${(rocRatio * 100).toFixed(1)}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </aside>
  );
};
