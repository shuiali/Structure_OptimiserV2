import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { Copy, Pin } from 'lucide-react';
import {
  DEFAULT_SOLVER_RULES,
  type EditableLeg,
  type FullChainSnapshot,
  type HealthResponse,
  type McEvolveCandidate,
  type PayoffMetricKey,
  type SnapshotSummary,
  type SolverRules,
  type StructurePayload,
} from './types/terminal';
import {
  evaluatePositionAtPoint,
  evaluateStructureBpr,
  type EvalLeg,
  type PricingMode,
  type SigmaBandMode,
} from './math/black76';
import { useDiscoveryStream } from './hooks/useDiscoveryStream';
import { useWatchlist } from './hooks/useWatchlist';
import { HeaderBar } from './components/HeaderBar';
import { DiscoveryRail } from './components/DiscoveryRail';
import { PayoffChart } from './components/PayoffChart';
import { TelemetryStrip } from './components/TelemetryStrip';
import { LegEditor } from './components/LegEditor';
import { McLab } from './components/McLab';
import { SegmentedPill } from './components/SegmentedPill';

const METRIC_OPTIONS: Array<{ value: PayoffMetricKey; label: string }> = [
  { value: 'pnl_usd', label: 'P&L ($)' },
  { value: 'pnl_pct', label: 'P&L (%)' },
  { value: 'delta', label: 'Δ' },
  { value: 'gamma', label: 'Γ' },
  { value: 'theta', label: 'Θ' },
  { value: 'vega', label: 'ν' },
  { value: 'volga', label: 'Volga' },
  { value: 'vanna', label: 'Vanna' },
];

export function App() {
  const [symbol, setSymbol] = useState('SPX');
  const [hasEnvTtCreds, setHasEnvTtCreds] = useState(true);
  const [snapshot, setSnapshot] = useState<SnapshotSummary | null>(null);
  const [fullSnapshot, setFullSnapshot] = useState<FullChainSnapshot | null>(null);
  const [snapshotLoading, setSnapshotLoading] = useState(false);
  const [snapshotError, setSnapshotError] = useState<string | null>(null);

  const [rules, setRules] = useState<SolverRules>(DEFAULT_SOLVER_RULES);
  const [maxBpr, setMaxBpr] = useState<number | null>(null);
  const [rvIvOverride, setRvIvOverride] = useState<number | null>(null);

  const [railCollapsed, setRailCollapsed] = useState(false);
  const [stageTab, setStageTab] = useState<'payoff' | 'mc'>('payoff');
  const [viewMode, setViewMode] = useState<'curve' | 'heatmap'>('curve');
  const [metric, setMetric] = useState<PayoffMetricKey>('pnl_usd');
  const [pricingMode, setPricingMode] = useState<PricingMode>('realistic');
  const [sizeScaler, setSizeScaler] = useState<'1x' | '2x' | 'fit'>('1x');
  const [sigmaMode, setSigmaMode] = useState<SigmaBandMode>('cone');
  const [globalIvOffset, setGlobalIvOffset] = useState(0);
  const [betaS, setBetaS] = useState(-0.8);

  const [selectedStructure, setSelectedStructure] = useState<StructurePayload | null>(null);
  const [pinnedGhost, setPinnedGhost] = useState<StructurePayload | null>(null);
  const [editableLegs, setEditableLegs] = useState<EditableLeg[]>([]);
  const [holdDays, setHoldDays] = useState(14);
  const [copyToast, setCopyToast] = useState(false);

  const discovery = useDiscoveryStream();
  const watchlist = useWatchlist();

  const fetchLiveSnapshot = useCallback(
    async (sym: string, creds?: { clientSecret: string; refreshToken: string }) => {
      setSnapshotLoading(true);
      setSnapshotError(null);
      try {
        const resp = await fetch('/api/snapshot', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            symbol: sym,
            source: 'live',
            tt_client_secret: creds?.clientSecret ?? null,
            tt_refresh_token: creds?.refreshToken ?? null,
          }),
        });
        if (!resp.ok) {
          const detail = await resp.json().catch(() => ({}));
          throw new Error(detail.detail || `Live snapshot failed (${resp.status})`);
        }
        const summary: SnapshotSummary = await resp.json();
        setSnapshot(summary);
        const fullResp = await fetch(`/api/snapshot/${summary.snapshot_id}`);
        if (fullResp.ok) {
          const full: FullChainSnapshot = await fullResp.json();
          setFullSnapshot(full);
        }
      } catch (err) {
        setSnapshotError((err as Error).message || 'Failed to load live Tastytrade quotes');
      } finally {
        setSnapshotLoading(false);
      }
    },
    []
  );

  // Boot health check + live snapshot when env creds exist
  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const hResp = await fetch('/api/health');
        if (hResp.ok && active) {
          const health: HealthResponse = await hResp.json();
          setHasEnvTtCreds(Boolean(health.has_env_tt_creds));
          if (health.has_env_tt_creds) {
            await fetchLiveSnapshot('SPX');
          }
        }
      } catch {
        // ignore initial offline error
      }
    })();
    return () => {
      active = false;
    };
  }, [fetchLiveSnapshot]);

  // Select first discovered structure automatically
  useEffect(() => {
    if (!selectedStructure && discovery.structures.length > 0) {
      const first = discovery.structures[0];
      setSelectedStructure(first);
      setHoldDays(first.best_hold_days);
      setEditableLegs(
        first.legs.map((l, i) => ({
          uid: `${first.id}_${i}`,
          symbol: l.symbol,
          expiration: l.expiration,
          option_type: l.option_type,
          strike: l.strike,
          qty: l.qty,
          bid: l.bid,
          ask: l.ask,
          mid: l.mid,
          iv: l.iv,
          entry_price: l.mid,
          iv_offset: 0,
          enabled: true,
        }))
      );
    }
  }, [discovery.structures, selectedStructure]);

  const handleSelectStructure = useCallback((s: StructurePayload) => {
    setSelectedStructure(s);
    setHoldDays(s.best_hold_days);
    setEditableLegs(
      s.legs.map((l, i) => ({
        uid: `${s.id}_${i}`,
        symbol: l.symbol,
        expiration: l.expiration,
        option_type: l.option_type,
        strike: l.strike,
        qty: l.qty,
        bid: l.bid,
        ask: l.ask,
        mid: l.mid,
        iv: l.iv,
        entry_price: l.mid,
        iv_offset: 0,
        enabled: true,
      }))
    );
  }, []);

  const scaleFactor = useMemo(() => {
    if (sizeScaler === '2x') return 2;
    if (sizeScaler === 'fit' && selectedStructure?.sizing?.n_for_budget) {
      return Math.max(1, selectedStructure.sizing.n_for_budget);
    }
    return 1;
  }, [selectedStructure, sizeScaler]);

  const toEvalLegs = useCallback(
    (legs: EditableLeg[], mult = 1): EvalLeg[] => {
      const exps = fullSnapshot?.expirations ?? [];
      return legs.map((l) => {
        const expObj = exps.find((e) => e.expiration === l.expiration);
        const contract = expObj?.contracts.find(
          (c) => c.option_type === l.option_type && c.strike === l.strike
        );
        return {
          strike: l.strike,
          option_type: l.option_type,
          qty: l.qty * mult,
          bid: l.bid,
          ask: l.ask,
          mid: l.entry_price,
          iv: l.iv,
          forward: expObj?.forward ?? snapshot?.spot ?? 5900,
          carry: expObj?.carry ?? 0.04,
          t_tr: expObj?.t_tr ?? 14 / 252,
          t_cal: expObj?.t_cal ?? 20 / 365,
          skew_slope: contract?.skew_slope ?? expObj?.skew_slope ?? 0,
          exp_atm_iv: expObj?.atm_iv ?? l.iv,
          expiration: l.expiration,
          iv_offset: l.iv_offset,
          enabled: l.enabled,
        };
      });
    },
    [fullSnapshot, snapshot?.spot]
  );

  const evalLegs = useMemo(
    () => toEvalLegs(editableLegs, scaleFactor),
    [editableLegs, scaleFactor, toEvalLegs]
  );

  const ghostEvalLegs = useMemo(() => {
    if (!pinnedGhost) return null;
    const gLegs: EditableLeg[] = pinnedGhost.legs.map((l, i) => ({
      uid: `ghost_${i}`,
      symbol: l.symbol,
      expiration: l.expiration,
      option_type: l.option_type,
      strike: l.strike,
      qty: l.qty,
      bid: l.bid,
      ask: l.ask,
      mid: l.mid,
      iv: l.iv,
      entry_price: l.mid,
      iv_offset: 0,
      enabled: true,
    }));
    return toEvalLegs(gLegs, 1);
  }, [pinnedGhost, toEvalLegs]);

  const spot = snapshot?.spot ?? 5900;
  const rate = snapshot?.rate ?? 0.045;
  const expTTr = useMemo(
    () => fullSnapshot?.expirations.map((e) => e.t_tr) ?? [14 / 252, 35 / 252],
    [fullSnapshot]
  );
  const expAtmIv = useMemo(
    () => fullSnapshot?.expirations.map((e) => e.atm_iv) ?? [0.16, 0.17],
    [fullSnapshot]
  );

  const liveBpr = useMemo(() => {
    if (evalLegs.length === 0) return selectedStructure?.metrics.bpr ?? 2500;
    const activeExps = evalLegs
      .filter((l) => l.enabled !== false && l.qty !== 0)
      .map((l) => l.expiration)
      .sort();
    const e1 = activeExps[0] ?? '';
    return evaluateStructureBpr(evalLegs, spot, rate, e1);
  }, [evalLegs, rate, selectedStructure?.metrics.bpr, spot]);

  const liveNetDebit = useMemo(() => {
    let debit = 0;
    for (const l of evalLegs) {
      if (l.enabled === false || l.qty === 0) continue;
      const hs = 0.5 * Math.max(0, l.ask - l.bid);
      if (l.qty > 0) {
        debit += l.qty * (100 * (l.mid + 0.25 * hs) + 1.5);
      } else {
        debit -= -l.qty * (100 * (l.mid - 0.25 * hs) - 1.5);
      }
    }
    return debit;
  }, [evalLegs]);

  const pointEval = useMemo(
    () =>
      evaluatePositionAtPoint(
        evalLegs,
        spot,
        spot,
        holdDays,
        rate,
        expTTr,
        expAtmIv,
        pricingMode,
        betaS,
        0.0,
        globalIvOffset
      ),
    [betaS, evalLegs, expAtmIv, expTTr, globalIvOffset, holdDays, pricingMode, rate, spot]
  );

  const maxHoldDays = useMemo(() => {
    if (evalLegs.length === 0) return 30;
    const minT = Math.min(...evalLegs.map((l) => l.t_tr));
    return Math.max(1, Math.round(minT * 252));
  }, [evalLegs]);

  const handleCopyOrder = () => {
    const lines = editableLegs
      .filter((l) => l.enabled && l.qty !== 0)
      .map(
        (l) =>
          `${l.qty > 0 ? 'BUY' : 'SELL'} ${Math.abs(l.qty * scaleFactor)} ${l.symbol} ${l.expiration} ${l.strike}${l.option_type} @ ${l.entry_price.toFixed(2)}`
      );
    if (lines.length > 0 && navigator.clipboard) {
      navigator.clipboard.writeText(lines.join('\n')).catch(() => {});
      setCopyToast(true);
      setTimeout(() => setCopyToast(false), 1800);
    }
  };

  return (
    <div className="flex h-screen flex-col gap-2.5 overflow-hidden p-2.5 max-[900px]:h-auto max-[900px]:overflow-y-auto">
      {/* Zone A: Floating Top Glass Command Bar */}
      <HeaderBar
        symbol={symbol}
        onChangeSymbol={(sym) => {
          setSymbol(sym);
          if (hasEnvTtCreds) fetchLiveSnapshot(sym);
        }}
        snapshot={snapshot}
        snapshotLoading={snapshotLoading}
        snapshotError={snapshotError}
        hasEnvTtCreds={hasEnvTtCreds}
        onRefreshLiveSnapshot={(creds) => fetchLiveSnapshot(symbol, creds)}
        rvIvOverride={rvIvOverride}
        onChangeRvIvOverride={setRvIvOverride}
        rules={rules}
        maxBpr={maxBpr}
        onChangeRules={setRules}
        onChangeMaxBpr={setMaxBpr}
        discoveryState={discovery.state}
        progress={discovery.progress}
        plan={discovery.plan}
        wave={discovery.wave}
        structuresCount={discovery.structures.length}
        nodeLimitWindows={discovery.nodeLimitWindows}
        onDiscover={() => {
          if (!snapshot) return;
          setSelectedStructure(null);
          discovery.start(snapshot.snapshot_id, rules, maxBpr);
        }}
        onPause={discovery.pause}
        onResume={discovery.resume}
        onStop={discovery.stop}
        onDigDeeper={discovery.digDeeper}
      />

      {(snapshotError || discovery.error) && (
        <div className="glass-panel flex items-center justify-between border-[#FF5D6C]/40 bg-[#FF5D6C]/10 px-3.5 py-2 text-[12px] text-[#FF5D6C]">
          <span>{snapshotError || discovery.error}</span>
          {snapshotError && (
            <button
              type="button"
              onClick={() => fetchLiveSnapshot(symbol)}
              className="glass-btn !h-6 text-[11px]"
            >
              Retry
            </button>
          )}
        </div>
      )}

      {/* Main 2-column Cockpit */}
      <div className="flex flex-1 min-h-0 gap-2.5 max-[900px]:flex-col">
        {/* Zone B: Discovery Rail */}
        <DiscoveryRail
          structures={discovery.structures}
          watchlist={watchlist.watchlist}
          selectedId={selectedStructure?.id ?? null}
          pinnedGhostId={pinnedGhost?.id ?? null}
          isStarred={watchlist.isStarred}
          onSelect={handleSelectStructure}
          onToggleStar={watchlist.toggleStar}
          onTogglePinGhost={(s) =>
            setPinnedGhost((cur) => (cur?.id === s.id ? null : s))
          }
          collapsed={railCollapsed}
          onToggleCollapse={() => setRailCollapsed((c) => !c)}
        />

        {/* Zone C: Main Workspace */}
        <main className="flex flex-1 flex-col gap-2.5 min-h-0 min-w-0">
          {/* Stage Action Strip */}
          <div className="glass-panel flex h-[40px] shrink-0 items-center justify-between gap-2 px-3 overflow-x-auto">
            <div className="flex items-center gap-2">
              <SegmentedPill<'payoff' | 'mc'>
                value={stageTab}
                onChange={setStageTab}
                options={[
                  { value: 'payoff', label: 'Payoff' },
                  { value: 'mc', label: 'Monte Carlo lab' },
                ]}
              />

              {stageTab === 'payoff' && (
                <div className="flex items-center gap-1">
                  {METRIC_OPTIONS.map((m) => (
                    <button
                      key={m.value}
                      type="button"
                      onClick={() => setMetric(m.value)}
                      className={`h-6 rounded-full px-2 text-[11px] font-medium transition-colors cursor-pointer ${
                        metric === m.value
                          ? 'bg-white/14 text-[#F2F4F8]'
                          : 'text-[#A1A9B8] hover:text-[#F2F4F8]'
                      }`}
                    >
                      {m.label}
                    </button>
                  ))}
                </div>
              )}
            </div>

            {stageTab === 'payoff' && (
              <div className="flex items-center gap-1.5">
                <SegmentedPill<'curve' | 'heatmap'>
                  value={viewMode}
                  onChange={setViewMode}
                  options={[
                    { value: 'curve', label: 'Curve' },
                    { value: 'heatmap', label: 'Heatmap' },
                  ]}
                />
                <button
                  type="button"
                  onClick={() =>
                    setPricingMode((p) =>
                      p === 'realistic' ? 'optionstrat' : 'realistic'
                    )
                  }
                  className={`glass-btn !h-6 !px-2 text-[11px] ${
                    pricingMode === 'optionstrat'
                      ? 'border-[#60B4FF]/40 bg-[#60B4FF]/15 text-[#60B4FF]'
                      : ''
                  }`}
                >
                  OptionStrat
                </button>
                <SegmentedPill<'1x' | '2x' | 'fit'>
                  value={sizeScaler}
                  onChange={setSizeScaler}
                  options={[
                    { value: '1x', label: '1×' },
                    { value: '2x', label: '2×' },
                    { value: 'fit', label: 'Fit' },
                  ]}
                />
                {selectedStructure && (
                  <button
                    type="button"
                    onClick={() =>
                      setPinnedGhost((cur) =>
                        cur?.id === selectedStructure.id ? null : selectedStructure
                      )
                    }
                    className={`glass-btn !h-6 !px-2 text-[11px] ${
                      pinnedGhost ? 'border-[#60B4FF]/40 text-[#60B4FF]' : ''
                    }`}
                  >
                    <Pin className="h-3 w-3" />
                    <span>Pin</span>
                  </button>
                )}
                <button
                  type="button"
                  onClick={handleCopyOrder}
                  disabled={editableLegs.length === 0}
                  className="glass-btn !h-6 !px-2.5 text-[11px]"
                >
                  <Copy className="h-3 w-3" />
                  <span>{copyToast ? 'Copied' : 'Copy order'}</span>
                </button>
              </div>
            )}
          </div>

          {stageTab === 'payoff' ? (
            <>
              {/* Hero Payoff Stage (~58% height) */}
              <div className="glass-panel flex flex-[1.4] min-h-0 flex-col p-2">
                {editableLegs.length === 0 ? (
                  <div className="flex flex-1 items-center justify-center text-[13px] text-[#6E7687]">
                    Press Discover to scan the live Tastytrade chain, or add legs below.
                  </div>
                ) : (
                  <PayoffChart
                    legs={evalLegs}
                    ghostLegs={ghostEvalLegs}
                    spot={spot}
                    rate={rate}
                    expTTr={expTTr}
                    expAtmIv={expAtmIv}
                    bpr={liveBpr}
                    bestHoldDays={selectedStructure?.best_hold_days ?? 14}
                    maxHoldDays={maxHoldDays}
                    holdDays={holdDays}
                    onChangeHoldDays={setHoldDays}
                    pricingMode={pricingMode}
                    metric={metric}
                    viewMode={viewMode}
                    globalIvOffset={globalIvOffset}
                    onChangeGlobalIvOffset={setGlobalIvOffset}
                    betaS={betaS}
                    onChangeBetaS={setBetaS}
                    sigmaMode={sigmaMode}
                    onChangeSigmaMode={setSigmaMode}
                    plateauSd={selectedStructure?.metrics.plateau_sd ?? null}
                  />
                )}
              </div>

              {/* Bottom Docks: Telemetry (5 cols) + Leg Editor (7 cols) */}
              <div className="grid flex-1 min-h-0 grid-cols-12 gap-2.5 max-[900px]:grid-cols-1">
                <div className="col-span-5 min-h-0 flex flex-col">
                  <TelemetryStrip
                    bpr={liveBpr}
                    netDebit={evalLegs.length > 0 ? liveNetDebit : (selectedStructure?.metrics.net_debit ?? 0)}
                    peakPnl={evalLegs.length > 0 ? pointEval.pnl_usd : (selectedStructure?.metrics.p_atm ?? pointEval.pnl_usd)}
                    slippageUsd={selectedStructure?.metrics.slippage_drag_usd ?? 0}
                    slippagePct={selectedStructure?.metrics.slippage_drag_pct ?? 0}
                    plateauSd={selectedStructure?.metrics.plateau_sd ?? null}
                    pointEval={pointEval}
                  />
                </div>
                <div className="col-span-7 min-h-0 flex flex-col">
                  <LegEditor
                    legs={editableLegs}
                    expirations={fullSnapshot?.expirations ?? []}
                    onChangeLegs={setEditableLegs}
                  />
                </div>
              </div>
            </>
          ) : (
            <McLab
              snapshotId={snapshot?.snapshot_id ?? null}
              legs={editableLegs}
              holdDays={holdDays}
              rvIvOverride={rvIvOverride}
              onChangeRvIvOverride={setRvIvOverride}
              onLoadCandidateIntoPayoff={(cand: McEvolveCandidate) => {
                setEditableLegs(
                  cand.legs.map((l, i) => ({
                    uid: `evolved_${Date.now()}_${i}`,
                    symbol: l.symbol,
                    expiration: l.expiration,
                    option_type: l.option_type,
                    strike: l.strike,
                    qty: l.qty,
                    bid: 1.0,
                    ask: 1.2,
                    mid: 1.1,
                    iv: 0.16,
                    entry_price: 1.1,
                    iv_offset: 0,
                    enabled: true,
                  }))
                );
                setStageTab('payoff');
              }}
            />
          )}
        </main>
      </div>
    </div>
  );
}

export default App;
