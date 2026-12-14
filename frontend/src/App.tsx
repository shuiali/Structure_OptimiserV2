import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  KeyRound,
  Pause,
  Play,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
  SlidersHorizontal,
  Sparkles,
} from 'lucide-react';
import { PayoffChart } from './components/PayoffChart';
import { LegEditor } from './components/LegEditor';
import {
  ChainSnapshot,
  Leg,
  StructureCandidate,
  StructureMetrics,
  getFrontSliceInfo,
  recomputeLiveMetrics,
} from './math/black76';

const INDEX_ETFS = new Set(['SPX', 'SPY', 'QQQ', 'IWM', 'XSP', 'NDX', 'RUT']);
const QUICK_TICKERS = ['SPX', 'SPY', 'QQQ', 'IWM', 'NVDA'];

interface ScanResponse {
  chain: ChainSnapshot;
  structures: StructureCandidate[];
  scan_ms: number;
}

function fmtSignedMoney(v: number): string {
  const s = v >= 0 ? '+' : '-';
  return `${s}$${Math.abs(Math.round(v)).toLocaleString()}`;
}

function formatScrubberTime(daysForward: number, frontDte: number): string {
  const mins = Math.round(daysForward * 1440);
  if (mins <= 0) return 'T+0 (Now)';
  const d = Math.floor(mins / 1440);
  const h = Math.floor((mins % 1440) / 60);
  const m = mins % 60;
  const remD = Math.max(frontDte - daysForward, 0);
  return `+${d}d ${String(h).padStart(2, '0')}h ${String(m).padStart(2, '0')}m  (T-${remD.toFixed(2)}d)`;
}

export default function App() {
  // Scan Controls
  const [symbol, setSymbol] = useState<string>('SPX');
  const [source, setSource] = useState<'synthetic_contango' | 'synthetic_backwardation' | 'live'>('synthetic_contango');
  const [minDte, setMinDte] = useState<number>(7);
  const [maxDte, setMaxDte] = useState<number>(45);
  const [holdDays, setHoldDays] = useState<number>(7);
  const [rvIvRatio, setRvIvRatio] = useState<number>(0.8);
  const [maxCapital, setMaxCapital] = useState<number>(0);
  const [engine, setEngine] = useState<'all' | 'desk' | 'milp'>('all');
  const [objective, setObjective] = useState<'balanced' | 'buffer' | 'ev_roc' | 'vol_resilient'>('balanced');

  // Optional session-only Tastytrade OAuth credentials (memory only, NEVER saved to disk/localStorage)
  const [ttClientSecret, setTtClientSecret] = useState<string>('');
  const [ttRefreshToken, setTtRefreshToken] = useState<string>('');
  const [hasEnvCreds, setHasEnvCreds] = useState<boolean>(false);
  const [showCredsModal, setShowCredsModal] = useState<boolean>(false);

  // Scan State
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [scanMs, setScanMs] = useState<number | null>(null);
  const [chain, setChain] = useState<ChainSnapshot | null>(null);
  const [structures, setStructures] = useState<StructureCandidate[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [editedLegs, setEditedLegs] = useState<Leg[]>([]);
  const [isCustomEdited, setIsCustomEdited] = useState<boolean>(false);
  const [railCollapsed, setRailCollapsed] = useState<boolean>(false);

  // Interactive Payoff Lab Controls (60 FPS client-side)
  const [optionstratMode, setOptionstratMode] = useState<boolean>(false);
  const [minutesForward, setMinutesForward] = useState<number>(7 * 1440);
  const [globalIvOffsetPct, setGlobalIvOffsetPct] = useState<number>(0.0);
  const [beta, setBeta] = useState<number>(-0.8);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);

  // Check backend health / env creds on mount
  useEffect(() => {
    fetch('/api/health')
      .then((r) => r.json())
      .then((d) => setHasEnvCreds(Boolean(d.has_env_tt_creds)))
      .catch(() => {});
  }, []);

  const selectedStructure = useMemo(
    () => structures.find((s) => s.id === selectedId) || null,
    [structures, selectedId]
  );

  const selectStructure = useCallback(
    (item: StructureCandidate) => {
      setSelectedId(item.id);
      setEditedLegs(item.legs.map((l) => ({ ...l })));
      setIsCustomEdited(false);
      setIsPlaying(false);
      const frontDte = Math.min(...item.legs.map((l) => l.dte));
      const targetDays = Math.min(holdDays, frontDte);
      setMinutesForward(Math.round(targetDays * 1440));
    },
    [holdDays]
  );

  const runScan = useCallback(
    async (overrideSymbol?: string) => {
      const sym = (overrideSymbol ?? symbol).trim().toUpperCase();
      if (!sym) return;
      setLoading(true);
      setError(null);
      setIsPlaying(false);
      try {
        const res = await fetch('/api/scan', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            symbol: sym,
            source,
            min_dte: minDte,
            max_dte: maxDte,
            hold_days: holdDays,
            rv_iv_ratio: rvIvRatio,
            beta,
            max_capital: maxCapital,
            engine,
            objective,
            tt_client_secret: source === 'live' && ttClientSecret ? ttClientSecret : undefined,
            tt_refresh_token: source === 'live' && ttRefreshToken ? ttRefreshToken : undefined,
          }),
        });
        if (!res.ok) {
          const detail = await res.json().catch(() => ({ detail: res.statusText }));
          throw new Error(detail.detail || `Scan failed (${res.status})`);
        }
        const data: ScanResponse = await res.json();
        setChain(data.chain);
        setStructures(data.structures);
        setScanMs(data.scan_ms);
        if (data.structures.length > 0) {
          const first = data.structures[0];
          setSelectedId(first.id);
          setEditedLegs(first.legs.map((l) => ({ ...l })));
          setIsCustomEdited(false);
          const frontDte = Math.min(...first.legs.map((l) => l.dte));
          setMinutesForward(Math.round(Math.min(holdDays, frontDte) * 1440));
        } else {
          setSelectedId(null);
          setEditedLegs([]);
        }
      } catch (e) {
        setError(e instanceof Error ? e.message : 'Scan failed');
      } finally {
        setLoading(false);
      }
    },
    [symbol, source, minDte, maxDte, holdDays, rvIvRatio, beta, maxCapital, engine, objective, ttClientSecret, ttRefreshToken]
  );

  // Auto-scan SPX Synthetic Contango once on startup
  const didInitRef = useRef(false);
  useEffect(() => {
    if (!didInitRef.current) {
      didInitRef.current = true;
      runScan('SPX');
    }
  }, [runScan]);

  // Adjust default RV/IV ratio cleanly when user switches ticker between Index/ETF and single stock
  const handleSymbolChange = (val: string) => {
    const up = val.toUpperCase();
    setSymbol(up);
    if (up.length >= 2) {
      setRvIvRatio(INDEX_ETFS.has(up) ? 0.8 : 0.9);
    }
  };

  // Front expiry bounds for 1-minute scrubber
  const { frontDte } = useMemo(() => getFrontSliceInfo(editedLegs, 7, 0.16), [editedLegs]);
  const maxMinutes = useMemo(() => Math.max(60, Math.round(frontDte * 1440)), [frontDte]);
  const clampedMinutes = Math.min(minutesForward, maxMinutes);
  const daysForward = clampedMinutes / 1440.0;

  // Smooth 60 FPS Play/Pause time-lapse animation
  useEffect(() => {
    if (!isPlaying) return;
    let rafId = 0;
    let lastTs = performance.now();
    const tick = (now: number) => {
      const dtSec = Math.min((now - lastTs) / 1000, 0.05);
      lastTs = now;
      // Sweep full front expiry in ~7 seconds
      const stepMins = Math.max(15, (maxMinutes / 7.0) * dtSec);
      setMinutesForward((prev) => {
        const next = prev + stepMins;
        if (next >= maxMinutes) {
          setIsPlaying(false);
          return maxMinutes;
        }
        return Math.round(next);
      });
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [isPlaying, maxMinutes]);

  // Live metrics (instant client-side recompute whenever user edits legs or global IV/beta)
  const liveMetrics: StructureMetrics | null = useMemo(() => {
    if (!chain || editedLegs.length === 0) return null;
    if (!isCustomEdited && selectedStructure && Math.abs(globalIvOffsetPct) < 1e-6) {
      return selectedStructure.metrics;
    }
    return recomputeLiveMetrics(editedLegs, chain, holdDays, rvIvRatio, beta, globalIvOffsetPct / 100.0);
  }, [chain, editedLegs, isCustomEdited, selectedStructure, holdDays, rvIvRatio, beta, globalIvOffsetPct]);

  const handleLegsChange = (next: Leg[]) => {
    setEditedLegs(next);
    setIsCustomEdited(true);
  };

  const isLiveBadge = chain?.source === 'LIVE';

  return (
    <div className="flex flex-col h-screen w-screen bg-[#090d14] text-slate-100 overflow-hidden">
      {/* TOP CONTROL BAR */}
      <header className="flex flex-wrap items-center gap-2 px-3 py-2 border-b border-slate-800/90 bg-[#0c121e] shrink-0">
        {/* Brand + Data Source Badge */}
        <div className="flex items-center gap-2 pr-2 border-r border-slate-800">
          <div className="flex items-center gap-1.5">
            <Sparkles className="w-4 h-4 text-cyan-400" />
            <span className="font-bold tracking-tight text-sm text-slate-100">SPX ARCHITECT</span>
          </div>
          {chain && (
            <span
              className={`inline-flex items-center gap-1.5 px-2 py-0.5 rounded text-[10px] font-mono font-semibold border ${
                isLiveBadge
                  ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40'
                  : 'bg-amber-500/15 text-amber-300 border-amber-500/40'
              }`}
            >
              <span
                className={`w-1.5 h-1.5 rounded-full ${
                  isLiveBadge ? 'bg-emerald-400 animate-pulse' : 'bg-amber-400'
                }`}
              />
              {isLiveBadge
                ? 'LIVE'
                : chain.source === 'SYNTHETIC_BACKWARDATION'
                ? 'SYNTHETIC · BACKWARDATION'
                : 'SYNTHETIC · CONTANGO'}
            </span>
          )}
        </div>

        {/* Ticker Input + Quick Pills */}
        <div className="flex items-center gap-1">
          <input
            type="text"
            value={symbol}
            onChange={(e) => handleSymbolChange(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && runScan()}
            className="w-16 bg-slate-900 border border-slate-700 rounded px-2 py-1 font-mono text-xs font-bold text-cyan-300 uppercase focus:outline-none focus:border-cyan-400"
            title="Ticker symbol (SPX, SPY, QQQ, IWM, XSP, NVDA...)"
          />
          <div className="hidden xl:flex items-center gap-0.5">
            {QUICK_TICKERS.map((tk) => (
              <button
                key={tk}
                onClick={() => {
                  handleSymbolChange(tk);
                  runScan(tk);
                }}
                className={`px-1.5 py-0.5 text-[10px] font-mono rounded cursor-pointer transition-colors ${
                  symbol === tk
                    ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40'
                    : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800'
                }`}
              >
                {tk}
              </button>
            ))}
          </div>
        </div>

        {/* Data Source */}
        <div className="flex items-center gap-1">
          <select
            value={source}
            onChange={(e) => setSource(e.target.value as typeof source)}
            className="bg-slate-900 border border-slate-700 rounded px-2 py-1 text-xs text-slate-200 focus:outline-none focus:border-cyan-400"
          >
            <option value="synthetic_contango">Synthetic (Contango)</option>
            <option value="synthetic_backwardation">Synthetic (Backwardation)</option>
            <option value="live">Live Tastytrade</option>
          </select>
          {source === 'live' && (
            <button
              onClick={() => setShowCredsModal((v) => !v)}
              className={`p-1.5 rounded border text-xs cursor-pointer ${
                hasEnvCreds || (ttClientSecret && ttRefreshToken)
                  ? 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300'
                  : 'border-amber-500/40 bg-amber-500/10 text-amber-300'
              }`}
              title="Session-only Tastytrade OAuth2 credentials (never saved to disk)"
            >
              <KeyRound className="w-3.5 h-3.5" />
            </button>
          )}
        </div>

        {/* DTE Range */}
        <label className="flex items-center gap-1 text-[11px] text-slate-400">
          <span>DTE</span>
          <input
            type="number"
            min={1}
            max={180}
            value={minDte}
            onChange={(e) => setMinDte(Math.max(1, Number(e.target.value)))}
            className="w-11 bg-slate-900 border border-slate-700 rounded px-1.5 py-1 font-mono text-xs text-slate-100 text-center"
          />
          <span>–</span>
          <input
            type="number"
            min={2}
            max={365}
            value={maxDte}
            onChange={(e) => setMaxDte(Math.max(minDte + 1, Number(e.target.value)))}
            className="w-11 bg-slate-900 border border-slate-700 rounded px-1.5 py-1 font-mono text-xs text-slate-100 text-center"
          />
        </label>

        {/* Hold Days */}
        <label className="flex items-center gap-1 text-[11px] text-slate-400">
          <span>Hold</span>
          <input
            type="number"
            min={1}
            max={60}
            step={1}
            value={holdDays}
            onChange={(e) => setHoldDays(Math.max(1, Number(e.target.value)))}
            className="w-11 bg-slate-900 border border-slate-700 rounded px-1.5 py-1 font-mono text-xs text-slate-100 text-center"
          />
          <span className="text-slate-500">d</span>
        </label>

        {/* RV/IV Ratio */}
        <label className="flex items-center gap-1 text-[11px] text-slate-400" title="Realized Vol / Implied Vol ratio (0.80 SPX/ETF, 0.90 single stocks)">
          <span>RV/IV</span>
          <input
            type="number"
            min={0.4}
            max={1.3}
            step={0.05}
            value={rvIvRatio}
            onChange={(e) => setRvIvRatio(Math.max(0.4, Math.min(1.3, Number(e.target.value))))}
            className="w-13 bg-slate-900 border border-slate-700 rounded px-1.5 py-1 font-mono text-xs text-slate-100 text-center"
          />
        </label>

        {/* Max Capital */}
        <label className="flex items-center gap-1 text-[11px] text-slate-400" title="0 = Unlimited capital">
          <span>Max Cap</span>
          <input
            type="number"
            min={0}
            step={1000}
            value={maxCapital}
            onChange={(e) => setMaxCapital(Math.max(0, Number(e.target.value)))}
            className="w-18 bg-slate-900 border border-slate-700 rounded px-1.5 py-1 font-mono text-xs text-slate-100 text-right"
          />
        </label>

        {/* Engine */}
        <select
          value={engine}
          onChange={(e) => setEngine(e.target.value as typeof engine)}
          className="bg-slate-900 border border-slate-700 rounded px-2 py-1 text-xs text-slate-200 focus:outline-none focus:border-cyan-400"
        >
          <option value="all">Engine: All</option>
          <option value="desk">Desk Structures</option>
          <option value="milp">VRP-MILP</option>
        </select>

        {/* Sort Objective */}
        <select
          value={objective}
          onChange={(e) => setObjective(e.target.value as typeof objective)}
          className="bg-slate-900 border border-slate-700 rounded px-2 py-1 text-xs text-slate-200 focus:outline-none focus:border-cyan-400"
        >
          <option value="balanced">Best Balanced (Wide Tent + EV)</option>
          <option value="buffer">Widest Sym Buffer</option>
          <option value="ev_roc">Highest VRP EV/ROC</option>
          <option value="vol_resilient">Best Vol-Resilient</option>
        </select>

        {/* Scan Button */}
        <button
          onClick={() => runScan()}
          disabled={loading}
          className="ml-auto flex items-center gap-1.5 px-3.5 py-1 rounded bg-cyan-500 hover:bg-cyan-400 disabled:bg-cyan-800 text-slate-950 font-semibold text-xs transition-colors cursor-pointer shadow-sm shadow-cyan-500/20"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
          {loading ? 'Scanning…' : 'Scan'}
        </button>
      </header>

      {/* Session-Only Tastytrade OAuth Popover */}
      {showCredsModal && source === 'live' && (
        <div className="px-4 py-2 bg-[#111827] border-b border-cyan-500/30 flex flex-wrap items-center gap-3 text-xs">
          <span className="text-cyan-300 font-medium flex items-center gap-1.5">
            <KeyRound className="w-3.5 h-3.5" />
            Session-Only Tastytrade OAuth2 (never saved to disk):
          </span>
          {hasEnvCreds && (
            <span className="text-emerald-400 text-[11px]">
              Env vars detected (leave blank to use TT_CLIENT_SECRET / TT_REFRESH_TOKEN)
            </span>
          )}
          <input
            type="password"
            placeholder="TT_CLIENT_SECRET"
            value={ttClientSecret}
            onChange={(e) => setTtClientSecret(e.target.value)}
            className="w-48 bg-slate-950 border border-slate-700 rounded px-2 py-1 font-mono text-xs text-slate-100"
          />
          <input
            type="password"
            placeholder="TT_REFRESH_TOKEN"
            value={ttRefreshToken}
            onChange={(e) => setTtRefreshToken(e.target.value)}
            className="w-56 bg-slate-950 border border-slate-700 rounded px-2 py-1 font-mono text-xs text-slate-100"
          />
          <button
            onClick={() => setShowCredsModal(false)}
            className="px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-200 cursor-pointer"
          >
            Done
          </button>
        </div>
      )}

      {/* Closed-Market Spot Anchor Banner or Error Banner */}
      {chain?.spot_anchored && (
        <div className="px-3 py-1 bg-amber-500/10 border-b border-amber-500/30 text-amber-200 text-[11px] font-mono flex items-center justify-between">
          <span className="flex items-center gap-2">
            <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0" />
            <span>Closed-Market Spot Anchor Active — {chain.anchor_reason}</span>
          </span>
          <span className="text-amber-300/70">{chain.as_of_et}</span>
        </div>
      )}
      {error && (
        <div className="px-3 py-1.5 bg-rose-500/15 border-b border-rose-500/40 text-rose-200 text-xs flex items-center justify-between">
          <span className="flex items-center gap-2">
            <ShieldAlert className="w-4 h-4 text-rose-400" />
            {error}
          </span>
          <button onClick={() => setError(null)} className="text-rose-300 hover:text-white text-xs cursor-pointer">
            Dismiss
          </button>
        </div>
      )}

      {/* MAIN WORKSPACE: LEFT COLLAPSIBLE RAIL + RIGHT PAYOFF LAB */}
      <div className="flex flex-1 min-h-0 overflow-hidden">
        {/* LEFT COLLAPSIBLE RAIL */}
        <aside
          className={`flex flex-col border-r border-slate-800/90 bg-[#0b1019] transition-all duration-150 shrink-0 ${
            railCollapsed ? 'w-9' : 'w-[310px]'
          }`}
        >
          <div className="flex items-center justify-between px-2.5 py-1.5 border-b border-slate-800/80 bg-[#0d1420]">
            {!railCollapsed && (
              <div className="flex items-center gap-2 min-w-0">
                <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-300 truncate">
                  Ranked Structures ({structures.length})
                </span>
                {scanMs !== null && (
                  <span className="text-[10px] font-mono text-slate-500">{Math.round(scanMs)}ms</span>
                )}
              </div>
            )}
            <button
              onClick={() => setRailCollapsed((c) => !c)}
              className="p-1 text-slate-400 hover:text-slate-100 rounded hover:bg-slate-800 cursor-pointer ml-auto"
              title={railCollapsed ? 'Expand structures list' : 'Collapse structures list'}
            >
              {railCollapsed ? <ChevronRight className="w-3.5 h-3.5" /> : <ChevronLeft className="w-3.5 h-3.5" />}
            </button>
          </div>

          {!railCollapsed && (
            <div className="flex-1 overflow-y-auto divide-y divide-slate-800/60">
              {structures.map((item) => {
                const m = item.metrics;
                const active = item.id === selectedId;
                const badgeCls =
                  m.badge === 'PASS'
                    ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40'
                    : m.badge === 'WARN'
                    ? 'bg-amber-500/15 text-amber-300 border-amber-500/40'
                    : 'bg-rose-500/15 text-rose-300 border-rose-500/40';
                return (
                  <button
                    key={item.id}
                    onClick={() => selectStructure(item)}
                    className={`w-full text-left px-2.5 py-2 transition-colors cursor-pointer ${
                      active
                        ? 'bg-cyan-500/12 border-l-2 border-l-cyan-400'
                        : 'hover:bg-slate-800/40 border-l-2 border-l-transparent'
                    }`}
                  >
                    {/* Title + Badge */}
                    <div className="flex items-start justify-between gap-1.5 mb-1">
                      <div className="min-w-0">
                        <div className="text-xs font-semibold text-slate-100 truncate">{item.name}</div>
                        <div className="flex items-center gap-1.5 text-[10px] text-slate-400 mt-0.5">
                          <span className="px-1.5 py-0 rounded bg-slate-800/90 text-cyan-300/90 font-medium">
                            {item.family}
                          </span>
                          <span className="font-mono">{item.legs.length} legs</span>
                          <span className="font-mono text-slate-500">Cap ${Math.round(m.capital).toLocaleString()}</span>
                        </div>
                      </div>
                      <span className={`px-1.5 py-0.5 text-[9px] font-mono font-bold rounded border shrink-0 ${badgeCls}`}>
                        {m.badge}
                      </span>
                    </div>

                    {/* Metrics Row 1: VRP EV / ROC / Win% */}
                    <div className="grid grid-cols-3 gap-1 font-mono text-[10px] mt-1.5">
                      <div>
                        <span className="text-slate-500 block text-[9px]">VRP EV</span>
                        <span className={m.vrp_ev >= 0 ? 'text-emerald-400 font-semibold' : 'text-rose-400 font-semibold'}>
                          {fmtSignedMoney(m.vrp_ev)}
                        </span>
                      </div>
                      <div>
                        <span className="text-slate-500 block text-[9px]">ROC %</span>
                        <span className={m.roc_pct >= 0 ? 'text-emerald-300' : 'text-rose-400'}>
                          {m.roc_pct >= 0 ? '+' : ''}
                          {m.roc_pct.toFixed(1)}%
                        </span>
                      </div>
                      <div>
                        <span className="text-slate-500 block text-[9px]">Win %</span>
                        <span className="text-slate-200">{m.win_prob.toFixed(1)}%</span>
                      </div>
                    </div>

                    {/* Metrics Row 2: Down/Up Buffer */}
                    <div className="flex items-center justify-between font-mono text-[10px] mt-1 pt-1 border-t border-slate-800/60 text-slate-300">
                      <span>
                        Dn{' '}
                        <span className="text-cyan-300">
                          {m.downside_open ? 'OPEN' : `${m.downside_buf_sd.toFixed(2)}σ`}
                        </span>
                        <span className="text-slate-500"> (-{m.downside_buf_pct.toFixed(1)}%)</span>
                      </span>
                      <span>
                        Up{' '}
                        <span className="text-cyan-300">
                          {m.upside_open ? 'OPEN' : `${m.upside_buf_sd.toFixed(2)}σ`}
                        </span>
                        <span className="text-slate-500"> (+{m.upside_buf_pct.toFixed(1)}%)</span>
                      </span>
                    </div>

                    {/* Metrics Row 3: ATM P&L at -3% / 0% / +3% IV */}
                    <div className="flex items-center justify-between font-mono text-[10px] mt-0.5 text-slate-400">
                      <span className="text-[9px] text-slate-500">IV -3/0/+3:</span>
                      <div className="flex items-center gap-1.5">
                        <span className={m.atm_pnl_iv_m3 > 0 ? 'text-emerald-400' : 'text-rose-400'}>
                          {fmtSignedMoney(m.atm_pnl_iv_m3)}
                        </span>
                        <span className="text-slate-600">/</span>
                        <span className={m.atm_pnl_iv_0 > 0 ? 'text-emerald-300 font-semibold' : 'text-rose-400'}>
                          {fmtSignedMoney(m.atm_pnl_iv_0)}
                        </span>
                        <span className="text-slate-600">/</span>
                        <span className={m.atm_pnl_iv_p3 > 0 ? 'text-emerald-400' : 'text-rose-400'}>
                          {fmtSignedMoney(m.atm_pnl_iv_p3)}
                        </span>
                      </div>
                    </div>
                  </button>
                );
              })}
              {!loading && structures.length === 0 && (
                <div className="p-6 text-center text-xs text-slate-500">
                  No structures matched current filters. Try raising Max Capital or widening DTE range.
                </div>
              )}
            </div>
          )}
        </aside>

        {/* RIGHT PAYOFF LAB */}
        <main className="flex-1 flex flex-col min-w-0 min-h-0 overflow-hidden">
          {chain && liveMetrics ? (
            <>
              {/* Compact Live Structure Telemetry Strip */}
              <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-1.5 border-b border-slate-800/80 bg-[#0b111c] shrink-0">
                <div className="flex items-center gap-2 min-w-0">
                  <span className="text-xs font-semibold text-slate-100 truncate">
                    {selectedStructure ? selectedStructure.name : 'Custom Structure'}
                  </span>
                  {isCustomEdited && (
                    <span className="px-1.5 py-0.5 text-[9px] font-mono rounded bg-cyan-500/20 text-cyan-300 border border-cyan-500/40">
                      LIVE EDITED
                    </span>
                  )}
                  <span
                    className={`px-1.5 py-0.5 text-[10px] font-mono font-bold rounded border ${
                      liveMetrics.badge === 'PASS'
                        ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40'
                        : liveMetrics.badge === 'WARN'
                        ? 'bg-amber-500/15 text-amber-300 border-amber-500/40'
                        : 'bg-rose-500/15 text-rose-300 border-rose-500/40'
                    }`}
                  >
                    {liveMetrics.badge}
                  </span>
                  {/* 5-Check Compact Pills */}
                  <div className="hidden 2xl:flex items-center gap-1 text-[10px] font-mono">
                    {[
                      ['DefRisk', liveMetrics.checks.defined_risk],
                      ['EV+', liveMetrics.checks.positive_ev],
                      ['Buf≥0.8σ', liveMetrics.checks.centered_buffer],
                      ['Dual-IV', liveMetrics.checks.dual_iv_survival],
                      ['Liq', liveMetrics.checks.liquidity],
                    ].map(([lbl, ok]) => (
                      <span
                        key={lbl as string}
                        className={`inline-flex items-center gap-0.5 px-1.5 py-0 rounded border ${
                          ok
                            ? 'bg-emerald-500/10 text-emerald-300/90 border-emerald-500/30'
                            : 'bg-rose-500/10 text-rose-300/90 border-rose-500/30'
                        }`}
                      >
                        <CheckCircle2 className="w-2.5 h-2.5" />
                        {lbl as string}
                      </span>
                    ))}
                  </div>
                </div>

                {/* Key Portfolio Telemetry */}
                <div className="flex flex-wrap items-center gap-3 font-mono text-[11px]">
                  <span>
                    <span className="text-slate-500">Spot </span>
                    <span className="text-slate-100 font-semibold">{chain.effective_spot.toFixed(2)}</span>
                  </span>
                  <span>
                    <span className="text-slate-500">Cap </span>
                    <span className="text-slate-200">${Math.round(liveMetrics.capital).toLocaleString()}</span>
                  </span>
                  <span>
                    <span className="text-slate-500">VRP EV </span>
                    <span className={liveMetrics.vrp_ev >= 0 ? 'text-emerald-400 font-semibold' : 'text-rose-400 font-semibold'}>
                      {fmtSignedMoney(liveMetrics.vrp_ev)} ({liveMetrics.roc_pct >= 0 ? '+' : ''}
                      {liveMetrics.roc_pct.toFixed(1)}%)
                    </span>
                  </span>
                  <span>
                    <span className="text-slate-500">SymBuf </span>
                    <span className="text-cyan-300 font-semibold">{liveMetrics.sym_buf_sd.toFixed(2)}σ</span>
                  </span>
                  <span className="text-slate-300">
                    Δ{liveMetrics.net_delta >= 0 ? '+' : ''}
                    {liveMetrics.net_delta.toFixed(1)} · Θ
                    <span className={liveMetrics.net_theta >= 0 ? 'text-emerald-400' : 'text-rose-400'}>
                      {liveMetrics.net_theta >= 0 ? '+' : ''}
                      {liveMetrics.net_theta.toFixed(0)}
                    </span>{' '}
                    · ν{liveMetrics.net_vega >= 0 ? '+' : ''}
                    {liveMetrics.net_vega.toFixed(0)} · Vlg
                    <span className="text-cyan-300">
                      {liveMetrics.net_volga >= 0 ? '+' : ''}
                      {liveMetrics.net_volga.toFixed(0)}
                    </span>
                  </span>
                </div>
              </div>

              {/* MAIN 60 FPS PAYOFF CHART (flex ~58%) */}
              <div className="flex-[58] min-h-[240px] relative">
                <PayoffChart
                  chain={chain}
                  legs={editedLegs}
                  metrics={liveMetrics}
                  daysForward={daysForward}
                  beta={beta}
                  globalIvOffset={globalIvOffsetPct / 100.0}
                  optionstratMode={optionstratMode}
                  onToggleOptionstrat={setOptionstratMode}
                />
              </div>

              {/* MINUTE-BY-MINUTE TIME & VOL CONTROL BAR */}
              <div className="flex flex-wrap items-center gap-3 px-3 py-2 border-t border-slate-800/90 bg-[#0d1420] shrink-0">
                {/* Play/Pause + Quick Jumps + 1-Min Scrubber */}
                <div className="flex items-center gap-2 flex-1 min-w-[340px]">
                  <button
                    onClick={() => {
                      if (clampedMinutes >= maxMinutes) setMinutesForward(0);
                      setIsPlaying((p) => !p);
                    }}
                    className="flex items-center justify-center w-7 h-7 rounded bg-cyan-500/20 hover:bg-cyan-500/30 text-cyan-300 border border-cyan-500/40 cursor-pointer shrink-0"
                    title="Play / Pause time-lapse to front expiry"
                  >
                    {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                  </button>

                  <div className="flex items-center gap-1 shrink-0">
                    {[
                      ['Now', 0],
                      ['+1d', 1440],
                      ['+3d', 3 * 1440],
                      ['+5d', 5 * 1440],
                      ['Expiry', maxMinutes],
                    ].map(([lbl, mins]) => {
                      const target = Math.min(mins as number, maxMinutes);
                      const isCur = Math.abs(clampedMinutes - target) <= 5;
                      return (
                        <button
                          key={lbl as string}
                          onClick={() => {
                            setIsPlaying(false);
                            setMinutesForward(target);
                          }}
                          className={`px-1.5 py-0.5 text-[10px] font-mono rounded border cursor-pointer transition-colors ${
                            isCur
                              ? 'bg-cyan-500/20 text-cyan-300 border-cyan-500/40'
                              : 'bg-slate-900 text-slate-400 border-slate-800 hover:text-slate-200'
                          }`}
                        >
                          {lbl as string}
                        </button>
                      );
                    })}
                  </div>

                  <input
                    type="range"
                    min={0}
                    max={maxMinutes}
                    step={1}
                    value={clampedMinutes}
                    onChange={(e) => {
                      setIsPlaying(false);
                      setMinutesForward(Number(e.target.value));
                    }}
                    className="flex-1 h-1.5"
                    title="1-minute resolution time scrubber from Now to Front Expiry 16:00 ET"
                  />
                  <span className="font-mono text-[11px] text-cyan-300 w-44 text-right shrink-0">
                    {formatScrubberTime(daysForward, frontDte)}
                  </span>
                </div>

                {/* Global IV Offset (-10% to +10%) & Spot-Vol Beta (-2.0 to 0.0) */}
                <div className="flex items-center gap-4 border-l border-slate-800 pl-3 shrink-0">
                  <div className="flex items-center gap-1.5">
                    <SlidersHorizontal className="w-3 h-3 text-slate-500" />
                    <span className="text-[11px] text-slate-400">Global IV</span>
                    <input
                      type="range"
                      min={-10}
                      max={10}
                      step={0.1}
                      value={globalIvOffsetPct}
                      onChange={(e) => setGlobalIvOffsetPct(Number(e.target.value))}
                      className="w-24 h-1.5"
                    />
                    <span
                      className={`font-mono text-[11px] w-12 text-right ${
                        globalIvOffsetPct > 0
                          ? 'text-emerald-400'
                          : globalIvOffsetPct < 0
                          ? 'text-rose-400'
                          : 'text-slate-300'
                      }`}
                    >
                      {globalIvOffsetPct >= 0 ? '+' : ''}
                      {globalIvOffsetPct.toFixed(1)}%
                    </span>
                    {Math.abs(globalIvOffsetPct) > 0.01 && (
                      <button
                        onClick={() => setGlobalIvOffsetPct(0)}
                        className="text-slate-400 hover:text-cyan-300 cursor-pointer"
                        title="Reset Global IV Offset"
                      >
                        <RotateCcw className="w-3 h-3" />
                      </button>
                    )}
                  </div>

                  <div className={`flex items-center gap-1.5 ${optionstratMode ? 'opacity-40 pointer-events-none' : ''}`}>
                    <span className="text-[11px] text-slate-400">Spot-Vol β</span>
                    <input
                      type="range"
                      min={-2.0}
                      max={0.0}
                      step={0.05}
                      value={beta}
                      onChange={(e) => setBeta(Number(e.target.value))}
                      className="w-20 h-1.5"
                    />
                    <span className="font-mono text-[11px] text-slate-200 w-10 text-right">{beta.toFixed(2)}</span>
                  </div>
                </div>
              </div>

              {/* BOTTOM INTERACTIVE LEG EDITOR (flex ~42%) */}
              <div className="flex-[42] min-h-[165px] overflow-hidden">
                <LegEditor
                  chain={chain}
                  legs={editedLegs}
                  onChangeLegs={handleLegsChange}
                  daysForward={daysForward}
                  beta={beta}
                  globalIvOffset={globalIvOffsetPct / 100.0}
                  optionstratMode={optionstratMode}
                />
              </div>
            </>
          ) : (
            <div className="flex-1 flex flex-col items-center justify-center text-slate-400 gap-3">
              <RefreshCw className={`w-8 h-8 text-cyan-400 ${loading ? 'animate-spin' : ''}`} />
              <div className="text-sm font-medium">
                {loading ? `Scanning ${symbol} structures & solving VRP-MILP…` : 'Click Scan to load option chain'}
              </div>
            </div>
          )}
        </main>
      </div>
    </div>
  );
}
