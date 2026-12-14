import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ChainSnapshot,
  EvalPoint,
  Leg,
  StructureMetrics,
  evaluatePnlOnly,
  evaluatePoint,
  getFrontSliceInfo,
} from '../math/black76';

export type ChartMetric = 'pnl' | 'pnlPct' | 'delta' | 'gamma' | 'theta' | 'vega' | 'volga';

interface PayoffChartProps {
  chain: ChainSnapshot;
  legs: Leg[];
  metrics: StructureMetrics;
  daysForward: number;
  beta: number;
  globalIvOffset: number;
  optionstratMode: boolean;
  onToggleOptionstrat: (val: boolean) => void;
}

const METRIC_TABS: { key: ChartMetric; label: string; unit: string }[] = [
  { key: 'pnl', label: 'P&L ($)', unit: '$' },
  { key: 'pnlPct', label: 'P&L (%)', unit: '%' },
  { key: 'delta', label: 'Delta', unit: 'Δ' },
  { key: 'gamma', label: 'Gamma', unit: 'Γ' },
  { key: 'theta', label: 'Theta', unit: '$/d' },
  { key: 'vega', label: 'Vega', unit: '$/1%' },
  { key: 'volga', label: 'Volga', unit: 'Vlg' },
];

function getMetricValue(pt: EvalPoint, metric: ChartMetric): number {
  switch (metric) {
    case 'pnl':
      return pt.pnl;
    case 'pnlPct':
      return pt.pnlPct;
    case 'delta':
      return pt.delta;
    case 'gamma':
      return pt.gamma;
    case 'theta':
      return pt.theta;
    case 'vega':
      return pt.vega;
    case 'volga':
      return pt.volga;
  }
}

function fmtVal(v: number, metric: ChartMetric): string {
  const sign = v > 0 ? '+' : '';
  if (metric === 'pnl') return `${sign}$${Math.round(v).toLocaleString()}`;
  if (metric === 'pnlPct') return `${sign}${v.toFixed(1)}%`;
  if (metric === 'gamma') return `${sign}${v.toFixed(3)}`;
  return `${sign}${v.toFixed(1)}`;
}

function fmtDaysOffset(days: number): string {
  if (days <= 0.0005) return 'Now';
  const totalMin = Math.round(days * 1440);
  const d = Math.floor(totalMin / 1440);
  const h = Math.floor((totalMin % 1440) / 60);
  const m = totalMin % 60;
  if (d === 0) return `+${h}h${m > 0 ? ` ${m}m` : ''}`;
  if (h === 0 && m === 0) return `+${d}d`;
  return `+${d}d ${h}h`;
}

export const PayoffChart: React.FC<PayoffChartProps> = ({
  chain,
  legs,
  metrics,
  daysForward,
  beta,
  globalIvOffset,
  optionstratMode,
  onToggleOptionstrat,
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  const [metric, setMetric] = useState<ChartMetric>('pnl');
  const [viewMode, setViewMode] = useState<'curve' | 'heatmap'>('curve');
  const [showGhost, setShowGhost] = useState<boolean>(true);
  const [size, setSize] = useState<{ w: number; h: number }>({ w: 900, h: 420 });

  const S0 = chain.effective_spot;
  const { frontDte, frontAtmIv } = useMemo(() => getFrontSliceInfo(legs, 7, 0.16), [legs]);
  const sigma1Move = useMemo(
    () => S0 * frontAtmIv * Math.sqrt(Math.max(metrics.hold_days || frontDte, 1) / 365.0),
    [S0, frontAtmIv, metrics.hold_days, frontDte]
  );

  const defaultSpan = useMemo(() => Math.max(S0 * 0.06, 3.2 * sigma1Move), [S0, sigma1Move]);
  const [xDomain, setXDomain] = useState<[number, number]>(() => [S0 - defaultSpan, S0 + defaultSpan]);

  // Reset xDomain cleanly when ticker or spot shifts meaningfully
  const prevSpotRef = useRef<number>(S0);
  useEffect(() => {
    if (Math.abs(S0 - prevSpotRef.current) / Math.max(prevSpotRef.current, 1) > 0.03) {
      prevSpotRef.current = S0;
      setXDomain([S0 - defaultSpan, S0 + defaultSpan]);
    }
  }, [S0, defaultSpan]);

  const resetZoom = useCallback(() => {
    setXDomain([S0 - defaultSpan, S0 + defaultSpan]);
  }, [S0, defaultSpan]);

  // Cursor / pan state
  const [hoverPos, setHoverPos] = useState<{ x: number; y: number } | null>(null);
  const dragRef = useRef<{ dragging: boolean; startX: number; startDomain: [number, number] }>({
    dragging: false,
    startX: 0,
    startDomain: [0, 0],
  });

  // ResizeObserver for crisp full-bleed canvas
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const { width, height } = entry.contentRect;
        if (width > 100 && height > 100) {
          setSize({ w: Math.floor(width), h: Math.floor(height) });
        }
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const activeLegs = useMemo(() => legs.filter((l) => l.enabled && l.qty !== 0), [legs]);

  // Compute curve series at 60 FPS (<1.5ms for 240 points)
  const curveData = useMemo(() => {
    const [xMin, xMax] = xDomain;
    const N = 220;
    const spots = new Array<number>(N);
    const selPts = new Array<EvalPoint>(N);
    const t0Pts = new Array<EvalPoint>(N);
    const expPts = new Array<EvalPoint>(N);
    const ghostVals = new Array<number>(N);

    const baseParams = {
      S0,
      r: chain.risk_free_rate,
      carryRate: chain.carry_rate,
      frontDte,
      frontAtmIv,
      beta: optionstratMode ? 0 : beta,
      globalIvOffset,
      optionstratMode,
      capital: metrics.capital,
    };

    for (let i = 0; i < N; i++) {
      const s = xMin + ((xMax - xMin) * i) / (N - 1);
      spots[i] = s;
      selPts[i] = evaluatePoint(activeLegs, s, { ...baseParams, daysForward });
      t0Pts[i] = evaluatePoint(activeLegs, s, { ...baseParams, daysForward: 0 });
      expPts[i] = evaluatePoint(activeLegs, s, { ...baseParams, daysForward: frontDte });
      if (!optionstratMode && showGhost) {
        const gPt = evaluatePoint(activeLegs, s, {
          ...baseParams,
          daysForward,
          beta: 0,
          optionstratMode: true,
        });
        ghostVals[i] = getMetricValue(gPt, metric);
      } else {
        ghostVals[i] = 0;
      }
    }

    // Dynamic breakevens along selected curve (when metric is P&L)
    const breakevens: number[] = [];
    if (metric === 'pnl' || metric === 'pnlPct') {
      for (let i = 0; i < N - 1; i++) {
        const v0 = selPts[i].pnl;
        const v1 = selPts[i + 1].pnl;
        if ((v0 <= 0 && v1 > 0) || (v0 >= 0 && v1 < 0)) {
          const frac = Math.abs(v0 - v1) > 1e-9 ? -v0 / (v1 - v0) : 0.5;
          breakevens.push(spots[i] + frac * (spots[i + 1] - spots[i]));
        }
      }
    }

    return { spots, selPts, t0Pts, expPts, ghostVals, breakevens };
  }, [
    xDomain,
    S0,
    chain.risk_free_rate,
    chain.carry_rate,
    frontDte,
    frontAtmIv,
    daysForward,
    beta,
    globalIvOffset,
    optionstratMode,
    metrics.capital,
    activeLegs,
    showGhost,
    metric,
  ]);

  // Compute Date x Price Heatmap matrix when in heatmap mode
  const heatmapData = useMemo(() => {
    if (viewMode !== 'heatmap') return null;
    const cols = 20;
    const rows = 26;
    const [xMin, xMax] = xDomain;
    const daysArr = new Array<number>(cols);
    const pricesArr = new Array<number>(rows);
    const grid: number[][] = [];
    let maxAbs = 100;

    for (let c = 0; c < cols; c++) {
      daysArr[c] = (frontDte * c) / (cols - 1);
    }
    for (let rIdx = 0; rIdx < rows; rIdx++) {
      // Top row = highest price, bottom row = lowest price
      pricesArr[rIdx] = xMax - ((xMax - xMin) * rIdx) / (rows - 1);
    }
    for (let rIdx = 0; rIdx < rows; rIdx++) {
      const rowVals = new Array<number>(cols);
      const s = pricesArr[rIdx];
      for (let c = 0; c < cols; c++) {
        const d = daysArr[c];
        const pnl = evaluatePnlOnly(
          activeLegs,
          s,
          S0,
          chain.risk_free_rate,
          chain.carry_rate,
          frontDte,
          frontAtmIv,
          d,
          optionstratMode ? 0 : beta,
          globalIvOffset,
          optionstratMode
        );
        const val = metric === 'pnlPct' && metrics.capital > 0 ? (100 * pnl) / metrics.capital : pnl;
        rowVals[c] = val;
        if (Math.abs(val) > maxAbs) maxAbs = Math.abs(val);
      }
      grid.push(rowVals);
    }
    return { cols, rows, daysArr, pricesArr, grid, maxAbs };
  }, [
    viewMode,
    xDomain,
    frontDte,
    activeLegs,
    S0,
    chain.risk_free_rate,
    chain.carry_rate,
    frontAtmIv,
    optionstratMode,
    beta,
    globalIvOffset,
    metric,
    metrics.capital,
  ]);

  // Draw Canvas2D frame
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const { w, h } = size;
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Clear terminal canvas background
    ctx.fillStyle = '#090d14';
    ctx.fillRect(0, 0, w, h);

    const pad = { left: 66, right: 20, top: 28, bottom: 32 };
    const plotW = Math.max(w - pad.left - pad.right, 10);
    const plotH = Math.max(h - pad.top - pad.bottom, 10);

    if (viewMode === 'heatmap' && heatmapData) {
      const { cols, rows, daysArr, pricesArr, grid, maxAbs } = heatmapData;
      const cellW = plotW / cols;
      const cellH = plotH / rows;
      const capScale = Math.max(maxAbs * 0.75, 100);

      for (let rIdx = 0; rIdx < rows; rIdx++) {
        for (let c = 0; c < cols; c++) {
          const val = grid[rIdx][c];
          const norm = Math.max(-1, Math.min(1, val / capScale));
          if (norm >= 0) {
            const a = 0.12 + 0.72 * Math.pow(norm, 0.75);
            ctx.fillStyle = `rgba(16, 185, 129, ${a.toFixed(3)})`;
          } else {
            const a = 0.12 + 0.72 * Math.pow(-norm, 0.75);
            ctx.fillStyle = `rgba(244, 63, 94, ${a.toFixed(3)})`;
          }
          const x = pad.left + c * cellW;
          const y = pad.top + rIdx * cellH;
          ctx.fillRect(x, y, cellW - 0.5, cellH - 0.5);

          if (cellW >= 34 && cellH >= 13) {
            ctx.fillStyle = 'rgba(241, 245, 249, 0.88)';
            ctx.font = '500 9px "JetBrains Mono", monospace';
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            const txt =
              metric === 'pnlPct'
                ? `${val >= 0 ? '+' : ''}${val.toFixed(0)}%`
                : `${val >= 0 ? '+' : ''}${Math.abs(val) >= 1000 ? (val / 1000).toFixed(1) + 'k' : Math.round(val)}`;
            ctx.fillText(txt, x + cellW * 0.5, y + cellH * 0.5);
          }
        }
      }

      // Spot horizontal reference line
      const [xMin, xMax] = xDomain;
      if (S0 >= xMin && S0 <= xMax) {
        const spotY = pad.top + ((xMax - S0) / (xMax - xMin)) * plotH;
        ctx.strokeStyle = 'rgba(34, 211, 238, 0.9)';
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(pad.left, spotY);
        ctx.lineTo(pad.left + plotW, spotY);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      // Y-axis price labels
      ctx.fillStyle = '#94a3b8';
      ctx.font = '500 10px "JetBrains Mono", monospace';
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      for (let rIdx = 0; rIdx < rows; rIdx += Math.max(1, Math.floor(rows / 8))) {
        const y = pad.top + (rIdx + 0.5) * cellH;
        ctx.fillText(pricesArr[rIdx].toFixed(0), pad.left - 8, y);
      }

      // X-axis time labels
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      for (let c = 0; c < cols; c += Math.max(1, Math.floor(cols / 6))) {
        const x = pad.left + (c + 0.5) * cellW;
        ctx.fillText(fmtDaysOffset(daysArr[c]), x, pad.top + plotH + 8);
      }

      // Highlight hovered cell
      if (hoverPos) {
        const c = Math.floor((hoverPos.x - pad.left) / cellW);
        const rIdx = Math.floor((hoverPos.y - pad.top) / cellH);
        if (c >= 0 && c < cols && rIdx >= 0 && rIdx < rows) {
          ctx.strokeStyle = '#e2e8f0';
          ctx.lineWidth = 1.5;
          ctx.strokeRect(pad.left + c * cellW, pad.top + rIdx * cellH, cellW, cellH);
        }
      }
      return;
    }

    // --- CURVE MODE ---
    const { spots, selPts, t0Pts, expPts, ghostVals, breakevens } = curveData;
    const [xMin, xMax] = xDomain;
    const selVals = selPts.map((p) => getMetricValue(p, metric));
    const t0Vals = t0Pts.map((p) => getMetricValue(p, metric));
    const expVals = expPts.map((p) => getMetricValue(p, metric));

    // Determine clean Y domain
    let yMin = Infinity;
    let yMax = -Infinity;
    const scanArr = (arr: number[]) => {
      for (const v of arr) {
        if (!Number.isFinite(v)) continue;
        if (v < yMin) yMin = v;
        if (v > yMax) yMax = v;
      }
    };
    scanArr(selVals);
    scanArr(t0Vals);
    scanArr(expVals);
    if (!optionstratMode && showGhost) scanArr(ghostVals);
    if (!Number.isFinite(yMin) || !Number.isFinite(yMax) || yMax - yMin < 1e-6) {
      yMin = -500;
      yMax = 500;
    }
    // Always include 0 line comfortably
    yMin = Math.min(yMin, 0);
    yMax = Math.max(yMax, 0);
    const yPad = (yMax - yMin) * 0.14;
    yMin -= yPad;
    yMax += yPad;

    const toX = (s: number) => pad.left + ((s - xMin) / (xMax - xMin)) * plotW;
    const toY = (v: number) => pad.top + ((yMax - v) / (yMax - yMin)) * plotH;
    const zeroY = toY(0);

    // ±1σ and ±2σ probability bands
    const drawBand = (sd: number, color: string) => {
      const lo = Math.max(xMin, S0 - sd * sigma1Move);
      const hi = Math.min(xMax, S0 + sd * sigma1Move);
      if (hi <= lo) return;
      ctx.fillStyle = color;
      ctx.fillRect(toX(lo), pad.top, toX(hi) - toX(lo), plotH);
    };
    drawBand(2.0, 'rgba(56, 189, 248, 0.035)');
    drawBand(1.0, 'rgba(56, 189, 248, 0.065)');

    // ±1σ / ±2σ subtle top labels
    ctx.font = '500 9px "JetBrains Mono", monospace';
    ctx.fillStyle = 'rgba(125, 211, 252, 0.55)';
    ctx.textAlign = 'center';
    for (const sd of [-2, -1, 1, 2]) {
      const sVal = S0 + sd * sigma1Move;
      if (sVal > xMin && sVal < xMax) {
        const bx = toX(sVal);
        ctx.strokeStyle = 'rgba(56, 189, 248, 0.12)';
        ctx.lineWidth = 1;
        ctx.setLineDash([2, 4]);
        ctx.beginPath();
        ctx.moveTo(bx, pad.top);
        ctx.lineTo(bx, pad.top + plotH);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillText(`${sd > 0 ? '+' : ''}${sd}σ`, bx, pad.top + 10);
      }
    }

    // Horizontal grid lines + Y axis labels
    const yTicks = 6;
    ctx.font = '500 10px "JetBrains Mono", monospace';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (let i = 0; i <= yTicks; i++) {
      const v = yMin + ((yMax - yMin) * i) / yTicks;
      const y = toY(v);
      ctx.strokeStyle = 'rgba(30, 41, 59, 0.65)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(pad.left + plotW, y);
      ctx.stroke();
      ctx.fillStyle = '#64748b';
      ctx.fillText(fmtVal(v, metric), pad.left - 8, y);
    }

    // Vertical grid lines + X axis price labels
    const xTicks = 8;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    for (let i = 0; i <= xTicks; i++) {
      const s = xMin + ((xMax - xMin) * i) / xTicks;
      const x = toX(s);
      ctx.strokeStyle = 'rgba(30, 41, 59, 0.45)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x, pad.top);
      ctx.lineTo(x, pad.top + plotH);
      ctx.stroke();
      ctx.fillStyle = '#64748b';
      const pct = ((s - S0) / S0) * 100;
      ctx.fillText(`${s.toFixed(s >= 1000 ? 0 : 1)} (${pct >= 0 ? '+' : ''}${pct.toFixed(1)}%)`, x, pad.top + plotH + 8);
    }

    // Bold zero reference line
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.45)';
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    ctx.moveTo(pad.left, zeroY);
    ctx.lineTo(pad.left + plotW, zeroY);
    ctx.stroke();

    // Clip plot area for curves & fills
    ctx.save();
    ctx.beginPath();
    ctx.rect(pad.left, pad.top, plotW, plotH);
    ctx.clip();

    // Selected Curve translucent GREEN fill above zero & RED fill below zero
    const drawFill = (positive: boolean) => {
      ctx.save();
      ctx.beginPath();
      if (positive) {
        ctx.rect(pad.left, pad.top, plotW, Math.max(zeroY - pad.top, 0));
      } else {
        ctx.rect(pad.left, zeroY, plotW, Math.max(pad.top + plotH - zeroY, 0));
      }
      ctx.clip();

      ctx.beginPath();
      ctx.moveTo(toX(spots[0]), zeroY);
      for (let i = 0; i < spots.length; i++) {
        ctx.lineTo(toX(spots[i]), toY(selVals[i]));
      }
      ctx.lineTo(toX(spots[spots.length - 1]), zeroY);
      ctx.closePath();

      const grad = ctx.createLinearGradient(0, pad.top, 0, pad.top + plotH);
      if (positive) {
        grad.addColorStop(0, 'rgba(16, 185, 129, 0.34)');
        grad.addColorStop(1, 'rgba(16, 185, 129, 0.04)');
      } else {
        grad.addColorStop(0, 'rgba(244, 63, 94, 0.05)');
        grad.addColorStop(1, 'rgba(244, 63, 94, 0.36)');
      }
      ctx.fillStyle = grad;
      ctx.fill();
      ctx.restore();
    };
    drawFill(true);
    drawFill(false);

    // Front Expiry dashed curve
    ctx.strokeStyle = 'rgba(245, 158, 11, 0.65)';
    ctx.lineWidth = 1.5;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    for (let i = 0; i < spots.length; i++) {
      const x = toX(spots[i]);
      const y = toY(expVals[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.setLineDash([]);

    // Optional OptionStrat Ghost comparison curve (in Realistic mode)
    if (!optionstratMode && showGhost) {
      ctx.strokeStyle = 'rgba(167, 139, 250, 0.72)';
      ctx.lineWidth = 1.5;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      for (let i = 0; i < spots.length; i++) {
        const x = toX(spots[i]);
        const y = toY(ghostVals[i]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // T+0 cyan line
    ctx.strokeStyle = 'rgba(34, 211, 238, 0.78)';
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    for (let i = 0; i < spots.length; i++) {
      const x = toX(spots[i]);
      const y = toY(t0Vals[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Primary Selected-Date/Minute Curve (Green >= 0, Red < 0)
    const drawPrimaryClip = (positive: boolean, strokeColor: string) => {
      ctx.save();
      ctx.beginPath();
      if (positive) {
        ctx.rect(pad.left, pad.top, plotW, Math.max(zeroY - pad.top + 1, 0));
      } else {
        ctx.rect(pad.left, zeroY - 1, plotW, Math.max(pad.top + plotH - zeroY + 1, 0));
      }
      ctx.clip();
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      for (let i = 0; i < spots.length; i++) {
        const x = toX(spots[i]);
        const y = toY(selVals[i]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.restore();
    };
    drawPrimaryClip(true, '#10b981');
    drawPrimaryClip(false, '#f43f5e');

    ctx.restore(); // unclip

    // Lower / Upper Exit Trigger markers (-5% capital)
    const drawExitTrigger = (price: number | null, label: string) => {
      if (price === null || price < xMin || price > xMax) return;
      const ex = toX(price);
      ctx.strokeStyle = 'rgba(251, 146, 60, 0.65)';
      ctx.lineWidth = 1.25;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(ex, pad.top);
      ctx.lineTo(ex, pad.top + plotH);
      ctx.stroke();
      ctx.setLineDash([]);

      const pillTxt = `${label} ${price.toFixed(0)}`;
      ctx.font = '600 9px "JetBrains Mono", monospace';
      const tw = ctx.measureText(pillTxt).width + 10;
      ctx.fillStyle = 'rgba(251, 146, 60, 0.16)';
      ctx.strokeStyle = 'rgba(251, 146, 60, 0.65)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(ex - tw / 2, pad.top + plotH - 19, tw, 15, 3);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = '#fdba74';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(pillTxt, ex, pad.top + plotH - 11.5);
    };
    drawExitTrigger(metrics.lower_exit_trigger, 'EXIT');
    drawExitTrigger(metrics.upper_exit_trigger, 'EXIT');

    // Spot vertical marker + top pill
    if (S0 >= xMin && S0 <= xMax) {
      const sx = toX(S0);
      ctx.strokeStyle = 'rgba(226, 232, 240, 0.65)';
      ctx.lineWidth = 1.25;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(sx, pad.top);
      ctx.lineTo(sx, pad.top + plotH);
      ctx.stroke();
      ctx.setLineDash([]);

      const spotTxt = `SPOT ${S0.toFixed(S0 >= 1000 ? 1 : 2)}`;
      ctx.font = '600 10px "JetBrains Mono", monospace';
      const tw = ctx.measureText(spotTxt).width + 12;
      ctx.fillStyle = '#0f172a';
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(sx - tw / 2, 6, tw, 18, 4);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = '#e0f2fe';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(spotTxt, sx, 15);
    }

    // Breakeven pills along the zero line
    for (const be of breakevens.slice(0, 4)) {
      if (be < xMin || be > xMax) continue;
      const bx = toX(be);
      ctx.fillStyle = '#10b981';
      ctx.beginPath();
      ctx.arc(bx, zeroY, 3.5, 0, Math.PI * 2);
      ctx.fill();

      const beTxt = `BE ${be.toFixed(be >= 1000 ? 0 : 1)}`;
      ctx.font = '600 9px "JetBrains Mono", monospace';
      const tw = ctx.measureText(beTxt).width + 10;
      const py = zeroY > pad.top + 26 ? zeroY - 20 : zeroY + 6;
      ctx.fillStyle = 'rgba(15, 23, 42, 0.92)';
      ctx.strokeStyle = 'rgba(16, 185, 129, 0.65)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(bx - tw / 2, py, tw, 15, 3);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = '#6ee7b7';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(beTxt, bx, py + 7.5);
    }

    // Crosshair on hover
    if (hoverPos && hoverPos.x >= pad.left && hoverPos.x <= pad.left + plotW && hoverPos.y >= pad.top && hoverPos.y <= pad.top + plotH) {
      const sHover = xMin + ((hoverPos.x - pad.left) / plotW) * (xMax - xMin);
      const idx = Math.max(0, Math.min(spots.length - 1, Math.round(((sHover - xMin) / (xMax - xMin)) * (spots.length - 1))));
      const valY = toY(selVals[idx]);

      ctx.strokeStyle = 'rgba(148, 163, 184, 0.45)';
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(hoverPos.x, pad.top);
      ctx.lineTo(hoverPos.x, pad.top + plotH);
      ctx.moveTo(pad.left, valY);
      ctx.lineTo(pad.left + plotW, valY);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = selVals[idx] >= 0 ? '#10b981' : '#f43f5e';
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(hoverPos.x, valY, 4.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
  }, [size, viewMode, curveData, heatmapData, xDomain, S0, sigma1Move, metric, optionstratMode, showGhost, metrics.lower_exit_trigger, metrics.upper_exit_trigger, hoverPos]);

  // Floating HUD readout at cursor
  const hudInfo = useMemo(() => {
    if (!hoverPos) return null;
    const pad = { left: 66, right: 20, top: 28, bottom: 32 };
    const plotW = Math.max(size.w - pad.left - pad.right, 10);
    const plotH = Math.max(size.h - pad.top - pad.bottom, 10);
    if (hoverPos.x < pad.left || hoverPos.x > pad.left + plotW || hoverPos.y < pad.top || hoverPos.y > pad.top + plotH) {
      return null;
    }

    const [xMin, xMax] = xDomain;
    let cursorSpot: number;
    let cursorDays = daysForward;

    if (viewMode === 'heatmap' && heatmapData) {
      const c = Math.max(0, Math.min(heatmapData.cols - 1, Math.floor(((hoverPos.x - pad.left) / plotW) * heatmapData.cols)));
      const rIdx = Math.max(0, Math.min(heatmapData.rows - 1, Math.floor(((hoverPos.y - pad.top) / plotH) * heatmapData.rows)));
      cursorSpot = heatmapData.pricesArr[rIdx];
      cursorDays = heatmapData.daysArr[c];
    } else {
      cursorSpot = xMin + ((hoverPos.x - pad.left) / plotW) * (xMax - xMin);
    }

    const baseParams = {
      S0,
      r: chain.risk_free_rate,
      carryRate: chain.carry_rate,
      frontDte,
      frontAtmIv,
      beta: optionstratMode ? 0 : beta,
      globalIvOffset,
      optionstratMode,
      capital: metrics.capital,
    };
    const sel = evaluatePoint(activeLegs, cursorSpot, { ...baseParams, daysForward: cursorDays });
    const t0 = evaluatePoint(activeLegs, cursorSpot, { ...baseParams, daysForward: 0 });
    const exp = evaluatePoint(activeLegs, cursorSpot, { ...baseParams, daysForward: frontDte });
    const pctMove = ((cursorSpot - S0) / S0) * 100;

    return { cursorSpot, cursorDays, pctMove, sel, t0, exp, flipLeft: hoverPos.x > size.w * 0.65 };
  }, [hoverPos, size, xDomain, viewMode, heatmapData, daysForward, S0, chain.risk_free_rate, chain.carry_rate, frontDte, frontAtmIv, optionstratMode, beta, globalIvOffset, metrics.capital, activeLegs]);

  // Mouse handlers (wheel zoom, click-drag pan, double-click reset)
  const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    const rect = e.currentTarget.getBoundingClientRect();
    const padLeft = 66;
    const plotW = Math.max(size.w - 86, 10);
    const relX = Math.max(0, Math.min(1, (e.clientX - rect.left - padLeft) / plotW));
    const [xMin, xMax] = xDomain;
    const center = xMin + relX * (xMax - xMin);
    const factor = e.deltaY > 0 ? 1.12 : 0.89;
    const newSpan = Math.max(S0 * 0.015, Math.min(S0 * 0.85, (xMax - xMin) * factor));
    const newMin = Math.max(1, center - relX * newSpan);
    setXDomain([newMin, newMin + newSpan]);
  };

  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (viewMode === 'heatmap') return;
    dragRef.current = { dragging: true, startX: e.clientX, startDomain: xDomain };
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    setHoverPos({ x: e.clientX - rect.left, y: e.clientY - rect.top });
    if (dragRef.current.dragging) {
      const dx = e.clientX - dragRef.current.startX;
      const plotW = Math.max(size.w - 86, 10);
      const [sMin, sMax] = dragRef.current.startDomain;
      const shift = -(dx / plotW) * (sMax - sMin);
      const nMin = Math.max(1, sMin + shift);
      setXDomain([nMin, nMin + (sMax - sMin)]);
    }
  };

  const handleMouseUp = () => {
    dragRef.current.dragging = false;
  };

  return (
    <div className="flex flex-col h-full bg-[#090d14] select-none">
      {/* Chart Header Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-1.5 border-b border-slate-800/80 bg-[#0c121d]">
        {/* Metric Tabs + Heatmap Toggle */}
        <div className="flex items-center gap-1">
          {METRIC_TABS.map((t) => (
            <button
              key={t.key}
              onClick={() => {
                setMetric(t.key);
                if (viewMode === 'heatmap' && t.key !== 'pnl' && t.key !== 'pnlPct') {
                  setViewMode('curve');
                }
              }}
              className={`px-2 py-0.5 text-[11px] font-medium rounded transition-colors cursor-pointer ${
                metric === t.key && viewMode === 'curve'
                  ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40'
                  : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/70 border border-transparent'
              }`}
            >
              {t.label}
            </button>
          ))}
          <div className="w-px h-4 bg-slate-800 mx-1" />
          <button
            onClick={() => setViewMode(viewMode === 'heatmap' ? 'curve' : 'heatmap')}
            className={`px-2 py-0.5 text-[11px] font-medium rounded transition-colors cursor-pointer ${
              viewMode === 'heatmap'
                ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/40'
                : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/70 border border-transparent'
            }`}
          >
            Date × Price Heatmap
          </button>
        </div>

        {/* Mode Toggle: OptionStrat vs Realistic + Ghost + Legend */}
        <div className="flex items-center gap-2">
          {!optionstratMode && viewMode === 'curve' && (
            <label className="flex items-center gap-1.5 text-[11px] text-violet-300/90 cursor-pointer">
              <input
                type="checkbox"
                checked={showGhost}
                onChange={(e) => setShowGhost(e.target.checked)}
                className="rounded border-slate-700 bg-slate-900 accent-violet-400"
              />
              <span>OptionStrat Ghost</span>
            </label>
          )}
          <div className="inline-flex rounded-md bg-slate-900 p-0.5 border border-slate-800">
            <button
              onClick={() => onToggleOptionstrat(false)}
              className={`px-2.5 py-0.5 text-[11px] font-medium rounded transition-colors cursor-pointer ${
                !optionstratMode
                  ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/40'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
              title="Two-Way Forward-Variance Conservation, Spot-Vol Beta, Realistic Bid-Ask Slippage & Fees"
            >
              Realistic (Spot-Vol / Fwd-Var)
            </button>
            <button
              onClick={() => onToggleOptionstrat(true)}
              className={`px-2.5 py-0.5 text-[11px] font-medium rounded transition-colors cursor-pointer ${
                optionstratMode
                  ? 'bg-violet-500/25 text-violet-200 border border-violet-500/40'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
              title="Constant IV (atm_ratio=1.0), beta=0, mid fills, zero exit drag (T+0 at spot = $0.00)"
            >
              OptionStrat (Mid / Const-IV)
            </button>
          </div>
          <button
            onClick={resetZoom}
            className="px-2 py-0.5 text-[10px] text-slate-400 hover:text-slate-100 border border-slate-800 hover:border-slate-700 rounded cursor-pointer"
            title="Double-click chart to reset zoom"
          >
            Reset Zoom
          </button>
        </div>
      </div>

      {/* Canvas Container */}
      <div ref={containerRef} className="relative flex-1 min-h-0 w-full overflow-hidden">
        <canvas
          ref={canvasRef}
          style={{ width: size.w, height: size.h }}
          className="block cursor-crosshair"
          onWheel={handleWheel}
          onMouseDown={handleMouseDown}
          onMouseMove={handleMouseMove}
          onMouseUp={handleMouseUp}
          onMouseLeave={() => {
            dragRef.current.dragging = false;
            setHoverPos(null);
          }}
          onDoubleClick={resetZoom}
        />

        {/* Compact Curve Legend (Top-Left) */}
        {viewMode === 'curve' && (
          <div className="pointer-events-none absolute top-2 left-[74px] flex items-center gap-3 text-[10px] font-mono bg-[#090d14]/80 px-2 py-0.5 rounded border border-slate-800/70">
            <span className="flex items-center gap-1 text-emerald-400">
              <span className="inline-block w-3 h-0.5 bg-emerald-400" />
              Selected ({fmtDaysOffset(daysForward)})
            </span>
            <span className="flex items-center gap-1 text-cyan-400">
              <span className="inline-block w-3 h-0.5 bg-cyan-400" />
              T+0
            </span>
            <span className="flex items-center gap-1 text-amber-400">
              <span className="inline-block w-3 h-0.5 border-t border-dashed border-amber-400" />
              Front Exp ({frontDte.toFixed(1)}d)
            </span>
            {!optionstratMode && showGhost && (
              <span className="flex items-center gap-1 text-violet-400">
                <span className="inline-block w-3 h-0.5 border-t border-dotted border-violet-400" />
                OptionStrat
              </span>
            )}
          </div>
        )}

        {/* Floating Crosshair HUD */}
        {hudInfo && hoverPos && (
          <div
            className="pointer-events-none absolute z-20 rounded-md border border-slate-700/80 bg-[#0b111c]/95 px-2.5 py-2 shadow-xl backdrop-blur-sm font-mono text-[11px]"
            style={{
              top: Math.max(8, Math.min(size.h - 148, hoverPos.y - 16)),
              left: hudInfo.flipLeft ? Math.max(72, hoverPos.x - 228) : Math.min(size.w - 222, hoverPos.x + 16),
              width: 212,
            }}
          >
            <div className="flex items-center justify-between border-b border-slate-800 pb-1 mb-1">
              <span className="font-semibold text-slate-100">
                {chain.symbol} {hudInfo.cursorSpot.toFixed(hudInfo.cursorSpot >= 1000 ? 1 : 2)}
              </span>
              <span className={hudInfo.pctMove >= 0 ? 'text-emerald-400' : 'text-rose-400'}>
                {hudInfo.pctMove >= 0 ? '+' : ''}
                {hudInfo.pctMove.toFixed(2)}%
              </span>
            </div>
            <div className="space-y-0.5 text-[10px]">
              <div className="flex justify-between">
                <span className="text-slate-400">{fmtDaysOffset(hudInfo.cursorDays)} P&amp;L:</span>
                <span className={hudInfo.sel.pnl >= 0 ? 'text-emerald-400 font-semibold' : 'text-rose-400 font-semibold'}>
                  {hudInfo.sel.pnl >= 0 ? '+' : ''}${Math.round(hudInfo.sel.pnl).toLocaleString()} (
                  {hudInfo.sel.pnlPct >= 0 ? '+' : ''}
                  {hudInfo.sel.pnlPct.toFixed(1)}%)
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-cyan-400/90">T+0 P&amp;L:</span>
                <span className="text-slate-200">
                  {hudInfo.t0.pnl >= 0 ? '+' : ''}${Math.round(hudInfo.t0.pnl).toLocaleString()}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-amber-400/90">Front Exp:</span>
                <span className="text-slate-200">
                  {hudInfo.exp.pnl >= 0 ? '+' : ''}${Math.round(hudInfo.exp.pnl).toLocaleString()}
                </span>
              </div>
              <div className="grid grid-cols-2 gap-x-2 pt-1 mt-1 border-t border-slate-800/80 text-slate-300">
                <span>Δ {hudInfo.sel.delta >= 0 ? '+' : ''}{hudInfo.sel.delta.toFixed(1)}</span>
                <span>Γ {hudInfo.sel.gamma.toFixed(3)}</span>
                <span>Θ {hudInfo.sel.theta >= 0 ? '+' : ''}{hudInfo.sel.theta.toFixed(1)}/d</span>
                <span>ν {hudInfo.sel.vega >= 0 ? '+' : ''}{hudInfo.sel.vega.toFixed(1)}</span>
                <span className="col-span-2 text-cyan-300/90">
                  Volga {hudInfo.sel.volga >= 0 ? '+' : ''}{hudInfo.sel.volga.toFixed(1)}
                </span>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
