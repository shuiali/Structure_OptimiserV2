import React, { useEffect, useRef, useState } from 'react';
import { Dna, Play, X } from 'lucide-react';
import type {
  EditableLeg,
  McEvolveCandidate,
  McEvolveResult,
  McResult,
} from '../types/terminal';
import { SegmentedPill } from './SegmentedPill';
import { fmtSigned } from '../math/payoffHud';

interface McLabProps {
  snapshotId: string | null;
  legs: EditableLeg[];
  holdDays: number;
  rvIvOverride: number | null;
  onChangeRvIvOverride: (val: number | null) => void;
  onLoadCandidateIntoPayoff: (cand: McEvolveCandidate) => void;
}

export const McLab: React.FC<McLabProps> = ({
  snapshotId,
  legs,
  holdDays,
  rvIvOverride,
  onChangeRvIvOverride,
  onLoadCandidateIntoPayoff,
}) => {
  const [targetBasis, setTargetBasis] = useState<'bpr' | 'peak'>('bpr');
  const [targetRocPct, setTargetRocPct] = useState(25);
  const [stopLossPct, setStopLossPct] = useState<0 | 50>(0);
  const [paths, setPaths] = useState(10000);
  const [seed, setSeed] = useState(42);
  const [rhoDown, setRhoDown] = useState(-0.75);
  const [rhoUp, setRhoUp] = useState(-0.35);
  const [volOfVol, setVolOfVol] = useState(0.85);
  const [stickiness, setStickiness] = useState(0.5);

  const [running, setRunning] = useState(false);
  const [progressPct, setProgressPct] = useState(0);
  const [result, setResult] = useState<McResult | null>(null);
  const [mcError, setMcError] = useState<string | null>(null);

  const [evolving, setEvolving] = useState(false);
  const [evolveResult, setEvolveResult] = useState<McEvolveResult | null>(null);
  const [showEvolveDrawer, setShowEvolveDrawer] = useState(false);

  const fanCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const histCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const heatCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const activeLegs = legs.filter((l) => l.enabled && l.qty !== 0);

  const handleRunMc = async () => {
    if (!snapshotId || activeLegs.length === 0) return;
    setRunning(true);
    setProgressPct(12);
    setMcError(null);
    try {
      const resp = await fetch('/api/mc/run?stream=0', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          snapshot_id: snapshotId,
          legs: activeLegs.map((l) => ({
            symbol: l.symbol,
            expiration: l.expiration,
            option_type: l.option_type,
            strike: l.strike,
            qty: l.qty,
            entry_price: l.entry_price,
            iv_override: l.iv_offset !== 0 ? l.iv + l.iv_offset : null,
          })),
          hold_days: Math.max(1, Math.round(holdDays)),
          target_roc_pct: targetRocPct,
          target_basis: targetBasis,
          stop_loss_pct: stopLossPct,
          paths,
          seed,
          rv_iv_override: rvIvOverride,
          rho_down: rhoDown,
          rho_up: rhoUp,
          vol_of_vol: volOfVol,
          stickiness,
        }),
      });
      if (!resp.ok) {
        const detail = await resp.json().catch(() => ({}));
        throw new Error(detail.detail || `MC run failed (${resp.status})`);
      }
      const data: McResult = await resp.json();
      setResult(data);
      setProgressPct(100);
    } catch (err) {
      setMcError((err as Error).message || 'Monte Carlo simulation failed');
    } finally {
      setRunning(false);
    }
  };

  const handleEvolve = async () => {
    if (!snapshotId || activeLegs.length === 0) return;
    setEvolving(true);
    setShowEvolveDrawer(true);
    setMcError(null);
    try {
      const resp = await fetch('/api/mc/evolve', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          snapshot_id: snapshotId,
          seed_legs: activeLegs.map((l) => ({
            symbol: l.symbol,
            expiration: l.expiration,
            option_type: l.option_type,
            strike: l.strike,
            qty: l.qty,
          })),
          hold_days: Math.max(1, Math.round(holdDays)),
          target_roc_pct: targetRocPct,
          target_basis: targetBasis,
          stop_loss_pct: stopLossPct,
          generations: 3,
          beam_width: 6,
          paths_per_eval: 2000,
          seed,
          rv_iv_override: rvIvOverride,
          rho_down: rhoDown,
          rho_up: rhoUp,
          vol_of_vol: volOfVol,
          stickiness,
        }),
      });
      if (!resp.ok) {
        const detail = await resp.json().catch(() => ({}));
        throw new Error(detail.detail || `MC evolve failed (${resp.status})`);
      }
      const data: McEvolveResult = await resp.json();
      setEvolveResult(data);
    } catch (err) {
      setMcError((err as Error).message || 'MC Beam Evolver failed');
    } finally {
      setEvolving(false);
    }
  };

  // Draw Path Fan
  useEffect(() => {
    const canvas = fanCanvasRef.current;
    if (!canvas || !result) return;
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth || 440;
    const h = canvas.clientHeight || 200;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    const { days, p5, p25, p50, p75, p95, sample_paths } = result.path_fan;
    if (days.length < 2) {
      ctx.restore();
      return;
    }

    const padL = 44;
    const padR = 14;
    const padT = 14;
    const padB = 22;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    const maxDay = Math.max(...days, 1);

    let minV = Math.min(...p5, -result.bpr * 0.25);
    let maxV = Math.max(...p95, result.target_usd * 1.15);
    if (maxV - minV < 1) {
      minV -= 100;
      maxV += 100;
    }

    const toX = (d: number) => padL + (d / maxDay) * plotW;
    const toY = (v: number) => padT + (1 - (v - minV) / (maxV - minV)) * plotH;

    // 5-95% ribbon
    ctx.fillStyle = 'rgba(96, 180, 255, 0.12)';
    ctx.beginPath();
    days.forEach((d, i) => (i === 0 ? ctx.moveTo(toX(d), toY(p95[i])) : ctx.lineTo(toX(d), toY(p95[i]))));
    for (let i = days.length - 1; i >= 0; i--) ctx.lineTo(toX(days[i]), toY(p5[i]));
    ctx.closePath();
    ctx.fill();

    // 25-75% ribbon
    ctx.fillStyle = 'rgba(96, 180, 255, 0.22)';
    ctx.beginPath();
    days.forEach((d, i) => (i === 0 ? ctx.moveTo(toX(d), toY(p75[i])) : ctx.lineTo(toX(d), toY(p75[i]))));
    for (let i = days.length - 1; i >= 0; i--) ctx.lineTo(toX(days[i]), toY(p25[i]));
    ctx.closePath();
    ctx.fill();

    // Sample paths (up to 60)
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.08)';
    ctx.lineWidth = 0.8;
    for (const sp of sample_paths.slice(0, 60)) {
      ctx.beginPath();
      sp.forEach((val, i) => {
        if (i >= days.length) return;
        if (i === 0) ctx.moveTo(toX(days[i]), toY(val));
        else ctx.lineTo(toX(days[i]), toY(val));
      });
      ctx.stroke();
    }

    // Median line
    ctx.strokeStyle = '#60B4FF';
    ctx.lineWidth = 2;
    ctx.beginPath();
    days.forEach((d, i) => (i === 0 ? ctx.moveTo(toX(d), toY(p50[i])) : ctx.lineTo(toX(d), toY(p50[i]))));
    ctx.stroke();

    // Target line
    const ty = toY(result.target_usd);
    ctx.strokeStyle = '#2EE59D';
    ctx.setLineDash([4, 4]);
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(padL, ty);
    ctx.lineTo(padL + plotW, ty);
    ctx.stroke();
    ctx.setLineDash([]);

    // Best hold days vertical amber marker
    const hx = toX(result.hold_days);
    ctx.strokeStyle = '#F2B84B';
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(hx, padT);
    ctx.lineTo(hx, padT + plotH);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = '#6E7687';
    ctx.font = '10px "IBM Plex Mono", monospace';
    ctx.fillText(`0d`, padL, h - 6);
    ctx.fillText(`${maxDay.toFixed(0)}d`, padL + plotW - 22, h - 6);
    ctx.restore();
  }, [result]);

  // Draw Outcome Histogram
  useEffect(() => {
    const canvas = histCanvasRef.current;
    if (!canvas || !result) return;
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth || 440;
    const h = canvas.clientHeight || 200;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    const { bin_edges_pct, counts, hit_mass_pct } = result.histogram;
    if (counts.length === 0) {
      ctx.restore();
      return;
    }

    const padL = 16;
    const padR = 54;
    const padT = 16;
    const padB = 22;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    const maxC = Math.max(...counts, 1);
    const bw = plotW / counts.length;

    counts.forEach((c, i) => {
      const edge = bin_edges_pct[i] ?? 0;
      const barH = (c / maxC) * plotH;
      ctx.fillStyle = edge >= 0 ? 'rgba(46, 229, 157, 0.72)' : 'rgba(255, 93, 108, 0.72)';
      ctx.fillRect(padL + i * bw + 0.5, padT + plotH - barH, Math.max(1, bw - 1), barH);
    });

    // Separate emerald Hit-Mass bar on right
    const hitH = Math.min(1, hit_mass_pct / 100) * plotH;
    ctx.fillStyle = '#2EE59D';
    ctx.fillRect(padL + plotW + 12, padT + plotH - hitH, 24, hitH);
    ctx.fillStyle = '#2EE59D';
    ctx.font = '600 10px "IBM Plex Mono", monospace';
    ctx.fillText(`${hit_mass_pct.toFixed(0)}%`, padL + plotW + 10, padT + plotH + 14);

    ctx.restore();
  }, [result]);

  // Draw Spot x IV Stress Heatmap
  useEffect(() => {
    const canvas = heatCanvasRef.current;
    if (!canvas || !result) return;
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth || 440;
    const h = canvas.clientHeight || 200;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    const { z_grid, iv_shift_grid, roc_matrix, breakeven_contour } = result.stress_heatmap;
    const rows = roc_matrix.length;
    const cols = rows > 0 ? roc_matrix[0].length : 0;
    if (rows === 0 || cols === 0) {
      ctx.restore();
      return;
    }

    const padL = 36;
    const padR = 14;
    const padT = 12;
    const padB = 22;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    const off = document.createElement('canvas');
    off.width = cols;
    off.height = rows;
    const octx = off.getContext('2d');
    if (octx) {
      const img = octx.createImageData(cols, rows);
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const val = roc_matrix[rows - 1 - r][c];
          const norm = Math.max(-1, Math.min(1, val / 40));
          const idx = (r * cols + c) * 4;
          if (norm >= 0) {
            img.data[idx] = Math.round(18 + norm * 28);
            img.data[idx + 1] = Math.round(32 + norm * 197);
            img.data[idx + 2] = Math.round(38 + norm * 119);
            img.data[idx + 3] = 235;
          } else {
            const k = -norm;
            img.data[idx] = Math.round(32 + k * 223);
            img.data[idx + 1] = Math.round(24 + k * 69);
            img.data[idx + 2] = Math.round(30 + k * 78);
            img.data[idx + 3] = 235;
          }
        }
      }
      octx.putImageData(img, 0, 0);
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(off, padL, padT, plotW, plotH);
    }

    // White breakeven contour points
    ctx.fillStyle = 'rgba(255,255,255,0.85)';
    const zMin = z_grid[0] ?? -3;
    const zMax = z_grid[z_grid.length - 1] ?? 3;
    const ivMin = iv_shift_grid[0] ?? -0.08;
    const ivMax = iv_shift_grid[iv_shift_grid.length - 1] ?? 0.08;
    for (const [z, ivs] of breakeven_contour) {
      const x = padL + ((z - zMin) / Math.max(zMax - zMin, 1e-6)) * plotW;
      const y = padT + (1 - (ivs - ivMin) / Math.max(ivMax - ivMin, 1e-6)) * plotH;
      ctx.fillRect(x - 1, y - 1, 2, 2);
    }

    // (0, 0) marker
    const x0 = padL + ((0 - zMin) / Math.max(zMax - zMin, 1e-6)) * plotW;
    const y0 = padT + (1 - (0 - ivMin) / Math.max(ivMax - ivMin, 1e-6)) * plotH;
    ctx.strokeStyle = '#F2B84B';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(x0, y0, 4, 0, Math.PI * 2);
    ctx.stroke();

    ctx.restore();
  }, [result]);

  return (
    <div className="relative flex flex-1 min-h-0 gap-2.5 overflow-hidden">
      {/* Left Glass Sidebar (260px) */}
      <aside className="glass-panel flex w-[260px] shrink-0 flex-col justify-between overflow-y-auto p-3 text-[12px]">
        <div className="space-y-3">
          <div>
            <div className="mb-1 text-[11px] text-[#A1A9B8]">Target basis</div>
            <SegmentedPill<'bpr' | 'peak'>
              value={targetBasis}
              onChange={setTargetBasis}
              options={[
                { value: 'bpr', label: '% of BPR' },
                { value: 'peak', label: '% of Peak' },
              ]}
            />
          </div>

          <div>
            <div className="mb-1 flex justify-between">
              <span className="text-[#A1A9B8]">Target</span>
              <span className="num font-semibold text-[#2EE59D]">+{targetRocPct}%</span>
            </div>
            <input
              type="range"
              min={10}
              max={50}
              step={1}
              value={targetRocPct}
              onChange={(e) => setTargetRocPct(Number(e.target.value))}
              className="w-full accent-[#2EE59D]"
            />
          </div>

          <div className="flex items-center justify-between">
            <span className="text-[#A1A9B8]">Stop-loss</span>
            <SegmentedPill<'0' | '50'>
              value={String(stopLossPct) as '0' | '50'}
              onChange={(v) => setStopLossPct(v === '50' ? 50 : 0)}
              options={[
                { value: '0', label: 'Off' },
                { value: '50', label: '−50% BPR' },
              ]}
            />
          </div>

          <div className="grid grid-cols-2 gap-2">
            <label className="text-[11px] text-[#A1A9B8]">
              Paths
              <input
                type="number"
                min={2000}
                max={50000}
                step={1000}
                value={paths}
                onChange={(e) => setPaths(Number(e.target.value))}
                className="num mt-0.5 w-full rounded-lg border border-white/10 bg-white/5 px-2 py-1 text-[#F2F4F8]"
              />
            </label>
            <label className="text-[11px] text-[#A1A9B8]">
              Seed
              <input
                type="number"
                value={seed}
                onChange={(e) => setSeed(Number(e.target.value))}
                className="num mt-0.5 w-full rounded-lg border border-white/10 bg-white/5 px-2 py-1 text-[#F2F4F8]"
              />
            </label>
          </div>

          <div>
            <div className="mb-1 flex justify-between">
              <span className="text-[#A1A9B8]">RV/IV override</span>
              <span className="num text-[#60B4FF]">
                {rvIvOverride !== null ? rvIvOverride.toFixed(2) : 'Live'}
              </span>
            </div>
            <input
              type="range"
              min={0.3}
              max={1.5}
              step={0.01}
              value={rvIvOverride ?? 1.0}
              onChange={(e) => onChangeRvIvOverride(parseFloat(e.target.value))}
              className="w-full accent-[#60B4FF]"
            />
          </div>

          <div className="grid grid-cols-2 gap-2">
            <label className="text-[11px] text-[#A1A9B8]">
              ρ_down
              <input
                type="number"
                step={0.05}
                value={rhoDown}
                onChange={(e) => setRhoDown(Number(e.target.value))}
                className="num mt-0.5 w-full rounded-lg border border-white/10 bg-white/5 px-2 py-1 text-[#F2F4F8]"
              />
            </label>
            <label className="text-[11px] text-[#A1A9B8]">
              ρ_up
              <input
                type="number"
                step={0.05}
                value={rhoUp}
                onChange={(e) => setRhoUp(Number(e.target.value))}
                className="num mt-0.5 w-full rounded-lg border border-white/10 bg-white/5 px-2 py-1 text-[#F2F4F8]"
              />
            </label>
            <label className="text-[11px] text-[#A1A9B8]">
              Vol-of-vol
              <input
                type="number"
                step={0.05}
                value={volOfVol}
                onChange={(e) => setVolOfVol(Number(e.target.value))}
                className="num mt-0.5 w-full rounded-lg border border-white/10 bg-white/5 px-2 py-1 text-[#F2F4F8]"
              />
            </label>
            <label className="text-[11px] text-[#A1A9B8]">
              Stickiness
              <input
                type="number"
                step={0.05}
                value={stickiness}
                onChange={(e) => setStickiness(Number(e.target.value))}
                className="num mt-0.5 w-full rounded-lg border border-white/10 bg-white/5 px-2 py-1 text-[#F2F4F8]"
              />
            </label>
          </div>
        </div>

        <div className="mt-4 space-y-2">
          {running && (
            <div className="h-1.5 overflow-hidden rounded-full bg-white/10">
              <div
                className="h-full bg-[#2EE59D] transition-all"
                style={{ width: `${progressPct}%` }}
              />
            </div>
          )}
          {result && (
            <div className="num text-center text-[11px] text-[#A1A9B8]">
              {result.convergence.engine === 'rust' ? 'Rust Rayon' : 'NumPy'} ·{' '}
              {result.convergence.elapsed_ms.toFixed(0)} ms
            </div>
          )}
          <button
            type="button"
            disabled={!snapshotId || activeLegs.length === 0 || running}
            onClick={handleRunMc}
            className="glass-btn glass-btn-primary w-full"
          >
            <Play className="h-3.5 w-3.5" />
            <span>{running ? 'Running…' : 'Run simulation'}</span>
          </button>
          <button
            type="button"
            disabled={!snapshotId || activeLegs.length === 0 || evolving}
            onClick={handleEvolve}
            className="glass-btn w-full"
          >
            <Dna className="h-3.5 w-3.5 text-[#60B4FF]" />
            <span>{evolving ? 'Evolving…' : 'Evolve in MC lab'}</span>
          </button>
        </div>
      </aside>

      {/* Right Scrollable Glass Bento */}
      <div className="flex-1 min-h-0 overflow-y-auto space-y-2.5 pr-1">
        {mcError && (
          <div className="glass-panel border-[#FF5D6C]/40 bg-[#FF5D6C]/10 p-3 text-[12px] text-[#FF5D6C]">
            {mcError}
          </div>
        )}

        {!result ? (
          <div className="glass-panel flex h-full items-center justify-center p-8 text-center text-[13px] text-[#A1A9B8]">
            Select a structure and press Run simulation to evaluate pathwise hit rate and tail risk.
          </div>
        ) : (
          <>
            {/* 10 KPI Tiles */}
            <div className="glass-panel p-3">
              <div className="grid grid-cols-5 gap-2">
                {[
                  { label: 'Hit %', val: `${result.metrics.hit_pct.toFixed(1)}%`, cls: 'text-[#2EE59D]' },
                  { label: 'Win %', val: `${result.metrics.win_pct.toFixed(1)}%`, cls: 'text-[#F2F4F8]' },
                  { label: 'Avg days', val: `${result.metrics.avg_days_to_exit.toFixed(1)}d`, cls: 'text-[#F2F4F8]' },
                  { label: 'EV', val: fmtSigned(result.metrics.mc_ev, 0, '$', ''), cls: result.metrics.mc_ev >= 0 ? 'text-[#2EE59D]' : 'text-[#FF5D6C]' },
                  { label: 'ROC %', val: fmtSigned(result.metrics.mc_roc_pct, 1, '', '%'), cls: result.metrics.mc_roc_pct >= 0 ? 'text-[#2EE59D]' : 'text-[#FF5D6C]' },
                  { label: 'ES5', val: fmtSigned(result.metrics.es5, 0, '$', ''), cls: 'text-[#FF5D6C]' },
                  { label: 'Win down', val: result.metrics.win_down != null ? `${result.metrics.win_down.toFixed(1)}%` : '—', cls: 'text-[#F2F4F8]' },
                  { label: 'Win up', val: result.metrics.win_up != null ? `${result.metrics.win_up.toFixed(1)}%` : '—', cls: 'text-[#F2F4F8]' },
                  { label: 'Win vol↑', val: result.metrics.win_vol_up != null ? `${result.metrics.win_vol_up.toFixed(1)}%` : '—', cls: 'text-[#F2F4F8]' },
                  { label: 'Win vol↓', val: result.metrics.win_vol_down != null ? `${result.metrics.win_vol_down.toFixed(1)}%` : '—', cls: 'text-[#F2F4F8]' },
                ].map((tile) => (
                  <div
                    key={tile.label}
                    className="rounded-xl border border-white/8 bg-white/[0.03] px-2.5 py-2"
                  >
                    <div className="text-[10.5px] text-[#A1A9B8]">{tile.label}</div>
                    <div className={`num text-[14px] font-semibold ${tile.cls}`}>{tile.val}</div>
                  </div>
                ))}
              </div>
              <div className="num mt-2 text-[11px] text-[#6E7687]">
                Binomial SE ±{result.convergence.hit_se_pct.toFixed(2)}% ({result.convergence.n_paths.toLocaleString('en-US')} paths, RV/IV {result.rv_iv_used.toFixed(2)})
              </div>
            </div>

            {/* Charts */}
            <div className="grid grid-cols-2 gap-2.5">
              <div className="glass-panel p-3">
                <div className="mb-1.5 text-[12px] font-semibold text-[#F2F4F8]">Path fan</div>
                <canvas ref={fanCanvasRef} className="h-[200px] w-full" />
              </div>
              <div className="glass-panel p-3">
                <div className="mb-1.5 text-[12px] font-semibold text-[#F2F4F8]">Outcome histogram</div>
                <canvas ref={histCanvasRef} className="h-[200px] w-full" />
              </div>
            </div>

            <div className="grid grid-cols-2 gap-2.5">
              <div className="glass-panel p-3">
                <div className="mb-1.5 text-[12px] font-semibold text-[#F2F4F8]">Spot × IV stress heatmap</div>
                <canvas ref={heatCanvasRef} className="h-[200px] w-full" />
              </div>

              <div className="glass-panel p-3 text-[12px]">
                <div className="mb-2 font-semibold text-[#F2F4F8]">Buffer expansion</div>
                <table className="w-full text-left">
                  <thead className="text-[11px] text-[#A1A9B8]">
                    <tr>
                      <th className="pb-1.5">Shock</th>
                      <th className="pb-1.5 text-right">Spot</th>
                      <th className="pb-1.5 text-right">BE down / up</th>
                      <th className="pb-1.5 text-right">Expansion</th>
                    </tr>
                  </thead>
                  <tbody className="num divide-y divide-white/8">
                    {result.buffer_expansion.map((row) => (
                      <tr key={row.shock_sigma}>
                        <td className="py-1.5 text-[#F2B84B]">
                          {row.shock_sigma > 0 ? `+${row.shock_sigma}` : row.shock_sigma}σ
                        </td>
                        <td className="py-1.5 text-right text-[#F2F4F8]">
                          {row.spot_shocked.toFixed(1)}
                        </td>
                        <td className="py-1.5 text-right text-[#A1A9B8]">
                          {row.be_down_sd.toFixed(2)}σ / {row.be_up_sd.toFixed(2)}σ
                        </td>
                        <td className="py-1.5 text-right text-[#2EE59D]">
                          {row.expansion_down.toFixed(2)}× / {row.expansion_up.toFixed(2)}×
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </>
        )}
      </div>

      {/* MC Beam Evolver Drawer */}
      {showEvolveDrawer && (
        <div className="glass-elevated absolute right-2 top-2 bottom-2 z-30 flex w-[380px] flex-col p-4">
          <div className="mb-3 flex items-center justify-between">
            <span className="font-semibold text-[#F2F4F8]">MC beam evolver</span>
            <button
              type="button"
              onClick={() => setShowEvolveDrawer(false)}
              className="text-[#A1A9B8] hover:text-[#F2F4F8] cursor-pointer"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
          {evolving ? (
            <div className="flex flex-1 items-center justify-center text-[12px] text-[#A1A9B8]">
              Evolving defined-risk mutations…
            </div>
          ) : evolveResult ? (
            <div className="flex-1 space-y-2.5 overflow-y-auto pr-1 text-[12px]">
              <div className="rounded-xl border border-white/10 bg-white/[0.04] p-2.5">
                <div className="text-[11px] text-[#A1A9B8]">Baseline</div>
                <div className="num mt-1 flex justify-between text-[#F2F4F8]">
                  <span>Hit {evolveResult.baseline.hit_pct.toFixed(1)}%</span>
                  <span>EV {fmtSigned(evolveResult.baseline.mc_ev, 0, '$', '')}</span>
                </div>
              </div>
              {evolveResult.candidates.map((cand, idx) => {
                const deltaHit = cand.hit_pct - evolveResult.baseline.hit_pct;
                return (
                  <div key={idx} className="glass-card space-y-1.5 p-2.5">
                    <div className="font-medium text-[#F2F4F8]">{cand.mutation_summary}</div>
                    <div className="num flex justify-between text-[11.5px] text-[#A1A9B8]">
                      <span className="text-[#2EE59D]">
                        {fmtSigned(deltaHit, 1, '', '%')} Hit
                      </span>
                      <span>
                        Down {cand.win_down.toFixed(0)}% / Up {cand.win_up.toFixed(0)}%
                      </span>
                      <span>EV {fmtSigned(cand.mc_ev, 0, '$', '')}</span>
                    </div>
                    <button
                      type="button"
                      onClick={() => {
                        onLoadCandidateIntoPayoff(cand);
                        setShowEvolveDrawer(false);
                      }}
                      className="glass-btn glass-btn-primary !h-7 w-full text-[11.5px]"
                    >
                      Load into Payoff
                    </button>
                  </div>
                );
              })}
            </div>
          ) : null}
        </div>
      )}
    </div>
  );
};
