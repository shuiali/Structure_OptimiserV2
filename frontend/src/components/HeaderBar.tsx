import React, { useState } from 'react';
import { SlidersHorizontal, KeyRound, RefreshCw, Play, Pause, Square, Sparkles } from 'lucide-react';
import type {
  DiscoveryPlan,
  DiscoveryProgress,
  SnapshotSummary,
  SolverRules,
} from '../types/terminal';
import type { DiscoveryState } from '../hooks/useDiscoveryStream';
import { SolverRulesPopover } from './SolverRulesPopover';

interface HeaderBarProps {
  symbol: string;
  onChangeSymbol: (sym: string) => void;
  snapshot: SnapshotSummary | null;
  snapshotLoading: boolean;
  snapshotError: string | null;
  hasEnvTtCreds: boolean;
  onRefreshLiveSnapshot: (creds?: { clientSecret: string; refreshToken: string }) => void;
  rvIvOverride: number | null;
  onChangeRvIvOverride: (val: number | null) => void;
  rules: SolverRules;
  maxBpr: number | null;
  onChangeRules: (next: SolverRules) => void;
  onChangeMaxBpr: (next: number | null) => void;
  discoveryState: DiscoveryState;
  progress: DiscoveryProgress | null;
  plan: DiscoveryPlan | null;
  wave: 1 | 2;
  structuresCount: number;
  nodeLimitWindows: number;
  onDiscover: () => void;
  onPause: () => void;
  onResume: () => void;
  onStop: () => void;
  onDigDeeper: () => void;
}

const SYMBOLS = ['SPX', 'SPY', 'QQQ', 'NVDA'];

function formatClockEt(iso?: string, marketOpen?: boolean): string {
  if (!iso) return '—';
  try {
    const d = new Date(iso);
    const fmt = new Intl.DateTimeFormat('en-US', {
      timeZone: 'America/New_York',
      weekday: 'short',
      hour: '2-digit',
      minute: '2-digit',
      hour12: false,
    });
    return `${fmt.format(d)} ET${marketOpen === false ? ' (Closed)' : ''}`;
  } catch {
    return iso;
  }
}

export const HeaderBar: React.FC<HeaderBarProps> = ({
  symbol,
  onChangeSymbol,
  snapshot,
  snapshotLoading,
  hasEnvTtCreds,
  onRefreshLiveSnapshot,
  rvIvOverride,
  onChangeRvIvOverride,
  rules,
  maxBpr,
  onChangeRules,
  onChangeMaxBpr,
  discoveryState,
  progress,
  plan,
  wave,
  structuresCount,
  nodeLimitWindows,
  onDiscover,
  onPause,
  onResume,
  onStop,
  onDigDeeper,
}) => {
  const [customSymbol, setCustomSymbol] = useState('');
  const [showCustomSym, setShowCustomSym] = useState(false);
  const [showVolPopover, setShowVolPopover] = useState(false);
  const [showRulesPopover, setShowRulesPopover] = useState(false);
  const [showCredsModal, setShowCredsModal] = useState(false);
  const [ttSecret, setTtSecret] = useState('');
  const [ttRefresh, setTtRefresh] = useState('');

  const volStats = snapshot?.vol_stats;
  const ivFront = volStats?.iv_atm_front ? (volStats.iv_atm_front * 100).toFixed(1) : '—';
  const rv20 = volStats?.hv?.['20'] != null ? (volStats.hv['20'] * 100).toFixed(1) : '—';
  const liveRvIv = volStats?.headline_rv_iv ?? null;
  const effectiveRvIv = rvIvOverride ?? liveRvIv;

  const isRunning = discoveryState === 'running';
  const isPaused = discoveryState === 'paused';
  const isActive = isRunning || isPaused;

  const totalWindows =
    progress?.windows_total ?? (plan ? plan.wave1_windows + plan.wave2_windows : 0);
  const doneWindows = progress?.windows_done ?? 0;
  const pctProgress = totalWindows > 0 ? Math.min(100, (doneWindows / totalWindows) * 100) : 0;

  return (
    <header className="glass-bar relative z-30 flex h-[56px] shrink-0 items-center justify-between gap-3 px-3.5">
      {/* Left: Symbol + Live Tastytrade source + Spot + Clock */}
      <div className="flex items-center gap-2.5 min-w-0">
        {!showCustomSym ? (
          <select
            aria-label="Symbol"
            value={SYMBOLS.includes(symbol) ? symbol : '__custom__'}
            onChange={(e) => {
              if (e.target.value === '__custom__') {
                setShowCustomSym(true);
                setCustomSymbol(symbol);
              } else {
                onChangeSymbol(e.target.value);
              }
            }}
            className="h-8 rounded-full border border-white/10 bg-white/[0.06] px-3 text-[13px] font-semibold text-[#F2F4F8] cursor-pointer"
          >
            {SYMBOLS.map((s) => (
              <option key={s} value={s} className="bg-[#121419]">
                {s}
              </option>
            ))}
            {!SYMBOLS.includes(symbol) && (
              <option value={symbol} className="bg-[#121419]">
                {symbol}
              </option>
            )}
            <option value="__custom__" className="bg-[#121419]">
              Custom…
            </option>
          </select>
        ) : (
          <form
            className="flex items-center gap-1"
            onSubmit={(e) => {
              e.preventDefault();
              const clean = customSymbol.trim().toUpperCase();
              if (clean) onChangeSymbol(clean);
              setShowCustomSym(false);
            }}
          >
            <input
              type="text"
              value={customSymbol}
              onChange={(e) => setCustomSymbol(e.target.value)}
              placeholder="Ticker"
              className="h-8 w-20 rounded-full border border-white/15 bg-white/10 px-2.5 text-[12.5px] uppercase text-[#F2F4F8]"
              autoFocus
            />
            <button type="submit" className="glass-btn !h-7 !px-2.5 text-[11.5px]">
              Go
            </button>
          </form>
        )}

        <div className="flex items-center gap-1.5 rounded-full border border-[#2EE59D]/25 bg-[#2EE59D]/10 px-2.5 py-1 text-[11.5px] text-[#2EE59D]">
          <span className="h-1.5 w-1.5 rounded-full bg-[#2EE59D]" />
          <span>Tastytrade live</span>
        </div>

        <button
          type="button"
          onClick={() => onRefreshLiveSnapshot()}
          disabled={snapshotLoading}
          title="Refresh live Tastytrade chain"
          className="glass-btn !h-7 !px-2.5 text-[11.5px]"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${snapshotLoading ? 'animate-spin' : ''}`} />
          <span>{snapshotLoading ? 'Syncing…' : 'Sync'}</span>
        </button>

        {!hasEnvTtCreds && (
          <button
            type="button"
            onClick={() => setShowCredsModal(true)}
            className="glass-btn !h-7 !px-2.5 text-[11.5px] text-[#F2B84B]"
          >
            <KeyRound className="h-3.5 w-3.5" />
            <span>Credentials</span>
          </button>
        )}

        {snapshot && (
          <div className="hidden xl:flex items-center gap-2.5 pl-1">
            <div className="flex items-baseline gap-1.5">
              <span className="num text-[15px] font-semibold text-[#F2F4F8]">
                {snapshot.spot.toLocaleString('en-US', {
                  minimumFractionDigits: 2,
                  maximumFractionDigits: 2,
                })}
              </span>
              {snapshot.spot_anchored && (
                <span
                  title="Closed-hours parity-implied spot S_imp"
                  className="rounded-full border border-[#60B4FF]/30 bg-[#60B4FF]/15 px-1.5 py-0.2 text-[10px] font-medium text-[#60B4FF]"
                >
                  S_imp
                </span>
              )}
            </div>
            <span className="text-[11.5px] text-[#A1A9B8]">
              {formatClockEt(snapshot.as_of, snapshot.clock?.market_open)}
            </span>
            <span className="num rounded-full border border-white/10 bg-white/[0.04] px-2 py-0.5 text-[11px] text-[#A1A9B8]">
              r {(snapshot.rate * 100).toFixed(2)}%
            </span>
          </div>
        )}
      </div>

      {/* Center: Polymarket-style Vol Telemetry Pill */}
      <div className="relative">
        <button
          type="button"
          onClick={() => {
            setShowVolPopover((v) => !v);
            setShowRulesPopover(false);
          }}
          className="glass-btn !h-8 gap-2 px-3 text-[12px]"
          aria-expanded={showVolPopover}
        >
          <span className="text-[#A1A9B8]">IV</span>
          <span className="num font-medium text-[#F2F4F8]">{ivFront}</span>
          <span className="text-white/20">·</span>
          <span className="text-[#A1A9B8]">RV20</span>
          <span className="num font-medium text-[#F2F4F8]">{rv20}</span>
          <span className="text-white/20">·</span>
          <span className="text-[#A1A9B8]">RV/IV</span>
          <span
            className={`num font-semibold ${
              rvIvOverride !== null ? 'text-[#F2B84B]' : 'text-[#2EE59D]'
            }`}
          >
            {effectiveRvIv !== null ? effectiveRvIv.toFixed(2) : '—'}
          </span>
        </button>

        {showVolPopover && (
          <div className="glass-elevated absolute left-1/2 top-[calc(100%+10px)] z-50 w-[300px] -translate-x-1/2 p-4 text-[12px]">
            <div className="mb-2 flex items-center justify-between">
              <span className="font-semibold text-[#F2F4F8]">RV/IV override</span>
              <span className="num font-medium text-[#2EE59D]">
                {effectiveRvIv !== null ? effectiveRvIv.toFixed(2) : '1.00'}
              </span>
            </div>
            <input
              type="range"
              min={0.3}
              max={1.5}
              step={0.01}
              value={effectiveRvIv ?? 1.0}
              onChange={(e) => onChangeRvIvOverride(parseFloat(e.target.value))}
              className="w-full accent-[#60B4FF]"
            />
            <div className="mt-2.5 flex items-center gap-2">
              <button
                type="button"
                onClick={() => onChangeRvIvOverride(1.0)}
                className="glass-btn !h-7 flex-1 text-[11.5px]"
              >
                Set to 1.00
              </button>
              <button
                type="button"
                onClick={() => onChangeRvIvOverride(null)}
                className="glass-btn !h-7 flex-1 text-[11.5px]"
              >
                Reset to live
              </button>
            </div>
            <p className="mt-2.5 text-[11px] text-[#6E7687]">
              Feeds Monte Carlo lab only — never alters MILP discovery.
            </p>
          </div>
        )}
      </div>

      {/* Right: Solver rules + Primary CTA */}
      <div className="relative flex items-center gap-2">
        <button
          type="button"
          onClick={() => {
            setShowRulesPopover((v) => !v);
            setShowVolPopover(false);
          }}
          className="glass-btn"
        >
          <SlidersHorizontal className="h-3.5 w-3.5 text-[#A1A9B8]" />
          <span>Solver rules</span>
        </button>

        {showRulesPopover && (
          <SolverRulesPopover
            rules={rules}
            maxBpr={maxBpr}
            onChangeRules={onChangeRules}
            onChangeMaxBpr={onChangeMaxBpr}
            onClose={() => setShowRulesPopover(false)}
          />
        )}

        {!isActive ? (
          <button
            type="button"
            disabled={!snapshot || snapshotLoading}
            onClick={onDiscover}
            className="glass-btn glass-btn-primary"
          >
            <Play className="h-3.5 w-3.5" />
            <span>Discover</span>
          </button>
        ) : (
          <div className="flex items-center gap-1.5">
            <span className="num hidden sm:inline-flex items-center gap-1.5 rounded-full border border-white/10 bg-white/[0.05] px-2.5 py-1 text-[11px] text-[#A1A9B8]">
              <span>W{wave}</span>
              <span>·</span>
              <span>
                {doneWindows}/{totalWindows}
              </span>
              <span>·</span>
              <span className="text-[#2EE59D]">{structuresCount} found</span>
              {progress?.elapsed_s != null && (
                <>
                  <span>·</span>
                  <span>{progress.elapsed_s.toFixed(0)}s</span>
                </>
              )}
            </span>
            <button
              type="button"
              onClick={isPaused ? onResume : onPause}
              className="glass-btn"
            >
              {isPaused ? <Play className="h-3.5 w-3.5" /> : <Pause className="h-3.5 w-3.5" />}
              <span>{isPaused ? 'Resume' : 'Pause'}</span>
            </button>
            <button
              type="button"
              onClick={onStop}
              className="glass-btn text-[#FF5D6C] border-[#FF5D6C]/30"
            >
              <Square className="h-3 w-3" />
              <span>Stop</span>
            </button>
          </div>
        )}

        {!isActive && nodeLimitWindows > 0 && (
          <button
            type="button"
            onClick={onDigDeeper}
            className="glass-btn border-[#F2B84B]/35 bg-[#F2B84B]/15 text-[#F2B84B]"
          >
            <Sparkles className="h-3.5 w-3.5" />
            <span>Dig deeper</span>
          </button>
        )}
      </div>

      {/* Bottom hairline shimmering progress bar */}
      {isActive && (
        <div className="pointer-events-none absolute bottom-0 left-3 right-3 h-[2px] overflow-hidden rounded-full bg-white/10">
          <div
            className="progress-shimmer relative h-full bg-[#2EE59D]/80 transition-all duration-200"
            style={{ width: `${Math.max(8, pctProgress)}%` }}
          />
          <span className="sr-only">
            Wave {wave} · {doneWindows}/{totalWindows} · {structuresCount} found
          </span>
        </div>
      )}

      {/* Session-only Tastytrade Credentials Modal */}
      {showCredsModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 backdrop-blur-sm">
          <form
            className="glass-elevated w-[380px] p-5"
            onSubmit={(e) => {
              e.preventDefault();
              onRefreshLiveSnapshot({
                clientSecret: ttSecret.trim(),
                refreshToken: ttRefresh.trim(),
              });
              setShowCredsModal(false);
            }}
          >
            <h2 className="text-[14px] font-semibold text-[#F2F4F8]">
              Tastytrade session credentials
            </h2>
            <p className="mt-1 text-[12px] text-[#A1A9B8]">
              Used in-memory for this session only to fetch live Tastytrade quotes.
            </p>
            <div className="mt-3 space-y-2.5">
              <label className="block text-[11.5px] text-[#A1A9B8]">
                Client secret
                <input
                  type="password"
                  required
                  value={ttSecret}
                  onChange={(e) => setTtSecret(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-white/12 bg-white/5 px-3 py-1.5 text-[12.5px] text-[#F2F4F8]"
                />
              </label>
              <label className="block text-[11.5px] text-[#A1A9B8]">
                Refresh token
                <input
                  type="password"
                  required
                  value={ttRefresh}
                  onChange={(e) => setTtRefresh(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-white/12 bg-white/5 px-3 py-1.5 text-[12.5px] text-[#F2F4F8]"
                />
              </label>
            </div>
            <div className="mt-4 flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setShowCredsModal(false)}
                className="glass-btn"
              >
                Cancel
              </button>
              <button type="submit" className="glass-btn glass-btn-primary">
                Connect
              </button>
            </div>
          </form>
        </div>
      )}
    </header>
  );
};
