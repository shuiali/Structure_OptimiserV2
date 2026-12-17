import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Pause, Play, RotateCcw } from 'lucide-react';
import {
  TRADING_DAYS_PER_YEAR,
  evaluatePositionAtPoint,
  type EvalLeg,
  type PricingMode,
  type SigmaBandMode,
} from '../math/black76';
import {
  applyCursorCenteredZoom,
  fmtSigned,
  priceToX,
  stepHudPosition,
  updateHudDomDirect,
  xToPrice,
  yValToPx,
  type HudDomRefs,
  type ViewportTransform,
} from '../math/payoffHud';
import type { PayoffMetricKey } from '../types/terminal';

declare global {
  interface Window {
    __PAYOFF_COMMITS__?: number;
  }
}

interface PayoffChartProps {
  legs: EvalLeg[];
  ghostLegs?: EvalLeg[] | null;
  spot: number;
  rate: number;
  expTTr: number[];
  expAtmIv: number[];
  bpr: number;
  bestHoldDays: number;
  maxHoldDays: number;
  holdDays: number;
  onChangeHoldDays: (days: number) => void;
  pricingMode: PricingMode;
  metric: PayoffMetricKey;
  viewMode: 'curve' | 'heatmap';
  globalIvOffset: number;
  onChangeGlobalIvOffset: (val: number) => void;
  betaS: number;
  onChangeBetaS: (val: number) => void;
  sigmaMode: SigmaBandMode;
  onChangeSigmaMode: (m: SigmaBandMode) => void;
  plateauSd?: { down: number; up: number } | null;
}

const PAD_LEFT = 16;
const PAD_RIGHT = 68;
const PAD_TOP = 26;
const PAD_BOTTOM = 44;

function extractMetric(
  ev: ReturnType<typeof evaluatePositionAtPoint>,
  metric: PayoffMetricKey,
  bpr: number
): number {
  switch (metric) {
    case 'pnl_usd':
      return ev.pnl_usd;
    case 'pnl_pct':
      return (ev.pnl_usd / Math.max(bpr, 1.0)) * 100.0;
    case 'delta':
      return ev.delta;
    case 'gamma':
      return ev.gamma;
    case 'theta':
      return ev.theta_per_td;
    case 'vega':
      return ev.vega;
    case 'volga':
      return ev.volga;
    case 'vanna':
      return ev.vanna;
  }
}

export const PayoffChart: React.FC<PayoffChartProps> = ({
  legs,
  ghostLegs = null,
  spot,
  rate,
  expTTr,
  expAtmIv,
  bpr,
  bestHoldDays,
  maxHoldDays,
  holdDays,
  onChangeHoldDays,
  pricingMode,
  metric,
  viewMode,
  globalIvOffset,
  onChangeGlobalIvOffset,
  betaS,
  onChangeBetaS,
  sigmaMode,
  onChangeSigmaMode,
  plateauSd,
}) => {
  // Track React commits inside PayoffChart for perf verification (must stay 0 on pointermove)
  useEffect(() => {
    window.__PAYOFF_COMMITS__ = (window.__PAYOFF_COMMITS__ ?? 0) + 1;
  });

  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasBaseRef = useRef<HTMLCanvasElement | null>(null);
  const canvasOverlayRef = useRef<HTMLCanvasElement | null>(null);

  const hudRefs = useRef<HudDomRefs>({
    container: null,
    priceVal: null,
    moveVal: null,
    sigmaVal: null,
    sigmaTick: null,
    pnlVal: null,
    retVal: null,
  });

  const [size, setSize] = useState<{ w: number; h: number }>({ w: 800, h: 420 });
  const [isPlaying, setIsPlaying] = useState(false);

  const frontIv = expAtmIv[0] ?? 0.16;
  const frontT = Math.max(expTTr[0] ?? 14 / TRADING_DAYS_PER_YEAR, 1 / TRADING_DAYS_PER_YEAR);
  const defaultSpanHalf = Math.max(spot * frontIv * Math.sqrt(frontT) * 3.2, spot * 0.04);

  const [priceRange, setPriceRange] = useState<{ min: number; max: number }>({
    min: spot - defaultSpanHalf,
    max: spot + defaultSpanHalf,
  });

  // Reset zoom when spot or legs identity changes significantly
  useEffect(() => {
    const half = Math.max(spot * frontIv * Math.sqrt(frontT) * 3.2, spot * 0.04);
    setPriceRange({ min: spot - half, max: spot + half });
  }, [spot, frontIv, frontT]);

  // Play/Pause time animation
  useEffect(() => {
    if (!isPlaying) return;
    let raf = 0;
    let last = performance.now();
    const step = (now: number) => {
      const dt = (now - last) / 1000;
      last = now;
      const next = holdDays + dt * Math.max(2, maxHoldDays / 5);
      if (next >= maxHoldDays) {
        onChangeHoldDays(maxHoldDays);
        setIsPlaying(false);
        return;
      }
      onChangeHoldDays(next);
      raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [holdDays, isPlaying, maxHoldDays, onChangeHoldDays]);

  // ResizeObserver
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = Math.max(200, Math.floor(entry.contentRect.width));
        const h = Math.max(180, Math.floor(entry.contentRect.height));
        setSize({ w, h });
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const sigmaHorizon = useMemo(() => {
    const tDays =
      sigmaMode === 'remaining'
        ? Math.max(0.25, maxHoldDays - holdDays)
        : Math.max(0.25, holdDays);
    return spot * frontIv * Math.sqrt(tDays / TRADING_DAYS_PER_YEAR);
  }, [frontIv, holdDays, maxHoldDays, sigmaMode, spot]);

  const evalArgs = useMemo(
    () => ({
      legs,
      ghostLegs,
      spot,
      rate,
      expTTr,
      expAtmIv,
      bpr,
      holdDays,
      maxHoldDays,
      pricingMode,
      betaS,
      globalIvOffset,
      metric,
    }),
    [
      betaS,
      bpr,
      expAtmIv,
      expTTr,
      ghostLegs,
      globalIvOffset,
      holdDays,
      legs,
      maxHoldDays,
      metric,
      pricingMode,
      rate,
      spot,
    ]
  );

  // Sample curve + compute Y bounds
  const sampled = useMemo(() => {
    const nPts = 220;
    const prices: number[] = [];
    const vals: number[] = [];
    const t0Vals: number[] = [];
    const e1Vals: number[] = [];
    const ghostVals: number[] = [];

    let minY = Infinity;
    let maxY = -Infinity;

    for (let i = 0; i < nPts; i++) {
      const p =
        priceRange.min +
        ((priceRange.max - priceRange.min) * i) / (nPts - 1);
      prices.push(p);

      const evH = evaluatePositionAtPoint(
        legs,
        p,
        spot,
        holdDays,
        rate,
        expTTr,
        expAtmIv,
        pricingMode,
        betaS,
        0.5,
        globalIvOffset
      );
      const vH = extractMetric(evH, metric, bpr);
      vals.push(vH);
      if (vH < minY) minY = vH;
      if (vH > maxY) maxY = vH;

      const ev0 = evaluatePositionAtPoint(
        legs,
        p,
        spot,
        0,
        rate,
        expTTr,
        expAtmIv,
        pricingMode,
        betaS,
        0.5,
        globalIvOffset
      );
      const v0 = extractMetric(ev0, metric, bpr);
      t0Vals.push(v0);
      if (v0 < minY) minY = v0;
      if (v0 > maxY) maxY = v0;

      const evE1 = evaluatePositionAtPoint(
        legs,
        p,
        spot,
        maxHoldDays,
        rate,
        expTTr,
        expAtmIv,
        pricingMode,
        betaS,
        0.5,
        globalIvOffset
      );
      const vE1 = extractMetric(evE1, metric, bpr);
      e1Vals.push(vE1);
      if (vE1 < minY) minY = vE1;
      if (vE1 > maxY) maxY = vE1;

      if (ghostLegs && ghostLegs.length > 0) {
        const evG = evaluatePositionAtPoint(
          ghostLegs,
          p,
          spot,
          holdDays,
          rate,
          expTTr,
          expAtmIv,
          pricingMode,
          betaS,
          0.5,
          globalIvOffset
        );
        const vG = extractMetric(evG, metric, bpr);
        ghostVals.push(vG);
      }
    }

    if (!Number.isFinite(minY) || !Number.isFinite(maxY)) {
      minY = -500;
      maxY = 500;
    }
    minY = Math.min(minY, 0);
    maxY = Math.max(maxY, 0);
    const targetVal =
      metric === 'pnl_usd' ? 0.25 * bpr : metric === 'pnl_pct' ? 25.0 : 0;
    if (metric === 'pnl_usd' || metric === 'pnl_pct') {
      maxY = Math.max(maxY, targetVal * 1.1);
    }
    const pad = Math.max((maxY - minY) * 0.14, 1e-3);
    return {
      prices,
      vals,
      t0Vals,
      e1Vals,
      ghostVals,
      minY: minY - pad,
      maxY: maxY + pad,
      targetVal,
    };
  }, [
    betaS,
    bpr,
    expAtmIv,
    expTTr,
    ghostLegs,
    globalIvOffset,
    holdDays,
    legs,
    maxHoldDays,
    metric,
    priceRange.max,
    priceRange.min,
    pricingMode,
    rate,
    spot,
  ]);

  const vp: ViewportTransform = useMemo(
    () => ({
      minPrice: priceRange.min,
      maxPrice: priceRange.max,
      minY: sampled.minY,
      maxY: sampled.maxY,
      padLeft: PAD_LEFT,
      padRight: PAD_RIGHT,
      padTop: PAD_TOP,
      padBottom: PAD_BOTTOM,
      cssWidth: size.w,
      cssHeight: size.h,
    }),
    [priceRange.max, priceRange.min, sampled.maxY, sampled.minY, size.h, size.w]
  );

  const vpRef = useRef<ViewportTransform>(vp);
  vpRef.current = vp;
  const evalRef = useRef(evalArgs);
  evalRef.current = evalArgs;
  const sigmaHorizonRef = useRef(sigmaHorizon);
  sigmaHorizonRef.current = sigmaHorizon;

  // Draw Base Canvas
  useEffect(() => {
    const canvas = canvasBaseRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(size.w * dpr);
    canvas.height = Math.round(size.h * dpr);
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, size.w, size.h);

    const plotW = size.w - PAD_LEFT - PAD_RIGHT;
    const plotH = size.h - PAD_TOP - PAD_BOTTOM;

    if (viewMode === 'heatmap') {
      // Bilinear HiDPI ImageData heatmap: X = Spot, Y = Hold Days (0..maxHoldDays)
      const gridW = Math.min(180, Math.max(60, Math.floor(plotW / 4)));
      const gridH = Math.min(90, Math.max(40, Math.floor(plotH / 4)));
      const off = document.createElement('canvas');
      off.width = gridW;
      off.height = gridH;
      const octx = off.getContext('2d');
      if (octx) {
        const img = octx.createImageData(gridW, gridH);
        const scaleAbs = Math.max(bpr * 0.35, 100);
        for (let gy = 0; gy < gridH; gy++) {
          const d = (1 - gy / Math.max(gridH - 1, 1)) * maxHoldDays;
          for (let gx = 0; gx < gridW; gx++) {
            const p =
              vp.minPrice + (gx / Math.max(gridW - 1, 1)) * (vp.maxPrice - vp.minPrice);
            const ev = evaluatePositionAtPoint(
              legs,
              p,
              spot,
              d,
              rate,
              expTTr,
              expAtmIv,
              pricingMode,
              betaS,
              0.5,
              globalIvOffset
            );
            const val = ev.pnl_usd;
            const norm = Math.max(-1, Math.min(1, val / scaleAbs));
            const idx = (gy * gridW + gx) * 4;
            if (norm >= 0) {
              img.data[idx] = Math.round(18 + norm * 28);
              img.data[idx + 1] = Math.round(32 + norm * 197);
              img.data[idx + 2] = Math.round(38 + norm * 119);
              img.data[idx + 3] = 225;
            } else {
              const k = -norm;
              img.data[idx] = Math.round(32 + k * 223);
              img.data[idx + 1] = Math.round(24 + k * 69);
              img.data[idx + 2] = Math.round(30 + k * 78);
              img.data[idx + 3] = 225;
            }
          }
        }
        octx.putImageData(img, 0, 0);
        ctx.imageSmoothingEnabled = true;
        ctx.drawImage(off, PAD_LEFT, PAD_TOP, plotW, plotH);
      }

      // Spot vertical line
      const sx = priceToX(spot, vp);
      ctx.strokeStyle = 'rgba(255,255,255,0.45)';
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(sx, PAD_TOP);
      ctx.lineTo(sx, PAD_TOP + plotH);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.restore();
      return;
    }

    // 1. ±2σ & ±1σ translucent bands
    const drawBand = (mult: number, fill: string, label: string) => {
      const xL = Math.max(PAD_LEFT, priceToX(spot - mult * sigmaHorizon, vp));
      const xR = Math.min(PAD_LEFT + plotW, priceToX(spot + mult * sigmaHorizon, vp));
      if (xR <= xL) return;
      ctx.fillStyle = fill;
      ctx.fillRect(xL, PAD_TOP, xR - xL, plotH);
      ctx.fillStyle = 'rgba(161, 169, 184, 0.72)';
      ctx.font = '500 10px "IBM Plex Mono", monospace';
      ctx.fillText(`-${label}`, xL + 4, PAD_TOP + 12);
      ctx.fillText(`+${label}`, Math.max(xL + 28, xR - 28), PAD_TOP + 12);
    };
    drawBand(2, 'rgba(96, 180, 255, 0.035)', '2σ');
    drawBand(1, 'rgba(96, 180, 255, 0.055)', '1σ');

    // 2. Grid lines & Y-axis labels
    const yTicks = 5;
    ctx.font = '400 10.5px "IBM Plex Mono", monospace';
    for (let i = 0; i <= yTicks; i++) {
      const v = vp.minY + ((vp.maxY - vp.minY) * i) / yTicks;
      const py = yValToPx(v, vp);
      ctx.strokeStyle = 'rgba(255,255,255,0.055)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(PAD_LEFT, py);
      ctx.lineTo(PAD_LEFT + plotW, py);
      ctx.stroke();

      ctx.fillStyle = '#6E7687';
      const txt =
        metric === 'pnl_usd'
          ? fmtSigned(v, 0, '$', '')
          : metric === 'pnl_pct'
          ? fmtSigned(v, 0, '', '%')
          : v.toFixed(1);
      ctx.fillText(txt, PAD_LEFT + plotW + 6, py + 3);
    }

    // Zero line
    const zeroY = yValToPx(0, vp);
    ctx.strokeStyle = 'rgba(255,255,255,0.20)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(PAD_LEFT, zeroY);
    ctx.lineTo(PAD_LEFT + plotW, zeroY);
    ctx.stroke();

    // +25% Profit Target line
    if (metric === 'pnl_usd' || metric === 'pnl_pct') {
      const tY = yValToPx(sampled.targetVal, vp);
      if (tY >= PAD_TOP && tY <= PAD_TOP + plotH) {
        ctx.save();
        ctx.strokeStyle = 'rgba(46, 229, 157, 0.55)';
        ctx.setLineDash([5, 5]);
        ctx.beginPath();
        ctx.moveTo(PAD_LEFT, tY);
        ctx.lineTo(PAD_LEFT + plotW, tY);
        ctx.stroke();
        ctx.fillStyle = '#2EE59D';
        ctx.font = '500 10px "IBM Plex Mono", monospace';
        ctx.fillText('+25% Target', PAD_LEFT + 8, tY - 5);
        ctx.restore();
      }
    }

    // Spot vertical line
    const spotX = priceToX(spot, vp);
    ctx.save();
    ctx.strokeStyle = 'rgba(255,255,255,0.22)';
    ctx.setLineDash([3, 4]);
    ctx.beginPath();
    ctx.moveTo(spotX, PAD_TOP);
    ctx.lineTo(spotX, PAD_TOP + plotH);
    ctx.stroke();
    ctx.restore();

    // Helper to stroke a polyline
    const strokeSeries = (ys: number[], color: string, width: number, dash: number[] = []) => {
      if (ys.length < 2) return;
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.setLineDash(dash);
      ctx.beginPath();
      for (let i = 0; i < ys.length; i++) {
        const px = priceToX(sampled.prices[i], vp);
        const py = yValToPx(ys[i], vp);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();
    };

    // Pinned Ghost overlay
    if (sampled.ghostVals.length === sampled.prices.length) {
      strokeSeries(sampled.ghostVals, 'rgba(96, 180, 255, 0.55)', 1.35, [5, 4]);
    }

    // T+0 icy-blue curve & E1 dashed amber curve
    strokeSeries(sampled.t0Vals, 'rgba(96, 180, 255, 0.45)', 1.15);
    strokeSeries(sampled.e1Vals, 'rgba(242, 184, 75, 0.55)', 1.2, [4, 4]);

    // Profit tent fill (jade above zero, coral below zero)
    const jadeGrad = ctx.createLinearGradient(0, PAD_TOP, 0, zeroY);
    jadeGrad.addColorStop(0, 'rgba(46, 229, 157, 0.34)');
    jadeGrad.addColorStop(1, 'rgba(46, 229, 157, 0.02)');

    const coralGrad = ctx.createLinearGradient(0, zeroY, 0, PAD_TOP + plotH);
    coralGrad.addColorStop(0, 'rgba(255, 93, 108, 0.02)');
    coralGrad.addColorStop(1, 'rgba(255, 93, 108, 0.32)');

    // Fill positive region
    ctx.save();
    ctx.beginPath();
    ctx.rect(PAD_LEFT, PAD_TOP, plotW, Math.max(0, zeroY - PAD_TOP));
    ctx.clip();
    ctx.beginPath();
    ctx.moveTo(priceToX(sampled.prices[0], vp), zeroY);
    for (let i = 0; i < sampled.prices.length; i++) {
      ctx.lineTo(priceToX(sampled.prices[i], vp), yValToPx(sampled.vals[i], vp));
    }
    ctx.lineTo(priceToX(sampled.prices[sampled.prices.length - 1], vp), zeroY);
    ctx.closePath();
    ctx.fillStyle = jadeGrad;
    ctx.fill();
    ctx.restore();

    // Fill negative region
    ctx.save();
    ctx.beginPath();
    ctx.rect(PAD_LEFT, zeroY, plotW, Math.max(0, PAD_TOP + plotH - zeroY));
    ctx.clip();
    ctx.beginPath();
    ctx.moveTo(priceToX(sampled.prices[0], vp), zeroY);
    for (let i = 0; i < sampled.prices.length; i++) {
      ctx.lineTo(priceToX(sampled.prices[i], vp), yValToPx(sampled.vals[i], vp));
    }
    ctx.lineTo(priceToX(sampled.prices[sampled.prices.length - 1], vp), zeroY);
    ctx.closePath();
    ctx.fillStyle = coralGrad;
    ctx.fill();
    ctx.restore();

    // Main curve split cleanly at zero crossings
    for (let i = 0; i < sampled.prices.length - 1; i++) {
      const p1 = sampled.prices[i];
      const p2 = sampled.prices[i + 1];
      const v1 = sampled.vals[i];
      const v2 = sampled.vals[i + 1];
      const x1 = priceToX(p1, vp);
      const y1 = yValToPx(v1, vp);
      const x2 = priceToX(p2, vp);
      const y2 = yValToPx(v2, vp);

      if ((v1 >= 0 && v2 >= 0) || (v1 < 0 && v2 < 0)) {
        ctx.strokeStyle = v1 >= 0 ? '#2EE59D' : '#FF5D6C';
        ctx.lineWidth = 1.85;
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.stroke();
      } else {
        const frac = Math.abs(v1) / Math.max(Math.abs(v1) + Math.abs(v2), 1e-9);
        const xz = x1 + (x2 - x1) * frac;
        ctx.lineWidth = 1.85;
        ctx.strokeStyle = v1 >= 0 ? '#2EE59D' : '#FF5D6C';
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(xz, zeroY);
        ctx.stroke();
        ctx.strokeStyle = v2 >= 0 ? '#2EE59D' : '#FF5D6C';
        ctx.beginPath();
        ctx.moveTo(xz, zeroY);
        ctx.lineTo(x2, y2);
        ctx.stroke();
      }
    }

    // Amber plateau bracket on zero line
    if (plateauSd && metric === 'pnl_usd') {
      const pLeft = spot - plateauSd.down * sigmaHorizon;
      const pRight = spot + plateauSd.up * sigmaHorizon;
      const xL = Math.max(PAD_LEFT, priceToX(pLeft, vp));
      const xR = Math.min(PAD_LEFT + plotW, priceToX(pRight, vp));
      if (xR > xL + 8) {
        ctx.save();
        ctx.strokeStyle = '#F2B84B';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(xL, zeroY - 4);
        ctx.lineTo(xL, zeroY + 4);
        ctx.moveTo(xL, zeroY);
        ctx.lineTo(xR, zeroY);
        ctx.moveTo(xR, zeroY - 4);
        ctx.lineTo(xR, zeroY + 4);
        ctx.stroke();
        ctx.fillStyle = '#F2B84B';
        ctx.font = '500 10.5px "IBM Plex Mono", monospace';
        const minP = Math.min(plateauSd.down, plateauSd.up);
        ctx.fillText(`±${minP.toFixed(1)}σ`, (xL + xR) / 2 - 18, zeroY - 7);
        ctx.restore();
      }
    }

    // Breakeven dots (collision-avoided)
    const bes: number[] = [];
    for (let i = 0; i < sampled.vals.length - 1; i++) {
      const v1 = sampled.vals[i];
      const v2 = sampled.vals[i + 1];
      if ((v1 < 0 && v2 >= 0) || (v1 >= 0 && v2 < 0)) {
        const f = Math.abs(v1) / Math.max(Math.abs(v1) + Math.abs(v2), 1e-9);
        bes.push(sampled.prices[i] + (sampled.prices[i + 1] - sampled.prices[i]) * f);
      }
    }
    let lastBeLabelX = -100;
    for (const be of bes) {
      const bx = priceToX(be, vp);
      ctx.fillStyle = '#F2F4F8';
      ctx.beginPath();
      ctx.arc(bx, zeroY, 3.2, 0, Math.PI * 2);
      ctx.fill();
      if (bx - lastBeLabelX > 52) {
        ctx.fillStyle = '#A1A9B8';
        ctx.font = '500 10px "IBM Plex Mono", monospace';
        ctx.fillText(be.toFixed(0), bx - 14, zeroY + 14);
        lastBeLabelX = bx;
      }
    }

    // X-axis price ticks
    ctx.fillStyle = '#6E7687';
    ctx.font = '400 10.5px "IBM Plex Mono", monospace';
    for (let i = 0; i <= 6; i++) {
      const p = vp.minPrice + ((vp.maxPrice - vp.minPrice) * i) / 6;
      const px = priceToX(p, vp);
      ctx.fillText(p.toFixed(0), px - 14, PAD_TOP + plotH + 16);
    }

    ctx.restore();
  }, [
    betaS,
    bpr,
    expAtmIv,
    expTTr,
    globalIvOffset,
    legs,
    maxHoldDays,
    metric,
    plateauSd,
    pricingMode,
    rate,
    sampled,
    sigmaHorizon,
    size.h,
    size.w,
    spot,
    viewMode,
    vp,
  ]);

  // Overlay Canvas + 0-React-Commit rAF HUD Loop
  const pointerRef = useRef<{ active: boolean; x: number; y: number }>({
    active: false,
    x: 0,
    y: 0,
  });
  const hudPosRef = useRef<{ x: number; y: number }>({ x: 40, y: 40 });
  const overlayRafRef = useRef<number | null>(null);
  const lastFrameTsRef = useRef<number>(performance.now());
  const dragRef = useRef<{ dragging: boolean; startX: number; startMin: number; startMax: number }>({
    dragging: false,
    startX: 0,
    startMin: 0,
    startMax: 0,
  });

  const renderOverlayFrame = useCallback(() => {
    overlayRafRef.current = null;
    const canvas = canvasOverlayRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const curVp = vpRef.current;
    if (
      canvas.width !== Math.round(curVp.cssWidth * dpr) ||
      canvas.height !== Math.round(curVp.cssHeight * dpr)
    ) {
      canvas.width = Math.round(curVp.cssWidth * dpr);
      canvas.height = Math.round(curVp.cssHeight * dpr);
    }
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, curVp.cssWidth, curVp.cssHeight);

    const ptr = pointerRef.current;
    if (!ptr.active) {
      if (hudRefs.current.container) {
        hudRefs.current.container.style.opacity = '0';
      }
      ctx.restore();
      return;
    }

    const plotW = curVp.cssWidth - curVp.padLeft - curVp.padRight;
    const plotH = curVp.cssHeight - curVp.padTop - curVp.padBottom;
    const clampedX = Math.max(curVp.padLeft, Math.min(curVp.padLeft + plotW, ptr.x));
    const price = xToPrice(clampedX, curVp);
    const ea = evalRef.current;

    const ev = evaluatePositionAtPoint(
      ea.legs,
      price,
      ea.spot,
      ea.holdDays,
      ea.rate,
      ea.expTTr,
      ea.expAtmIv,
      ea.pricingMode,
      ea.betaS,
      0.5,
      ea.globalIvOffset
    );
    const yVal = extractMetric(ev, ea.metric, ea.bpr);
    const dotY = Math.max(curVp.padTop, Math.min(curVp.padTop + plotH, yValToPx(yVal, curVp)));

    // 1px dashed crosshair
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.28)';
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(clampedX, curVp.padTop);
    ctx.lineTo(clampedX, curVp.padTop + plotH);
    ctx.stroke();
    ctx.setLineDash([]);

    // 4.5px glowing dot snapped to exact analytic curve
    const dotColor = ev.pnl_usd >= 0 ? '#2EE59D' : '#FF5D6C';
    ctx.save();
    ctx.shadowColor = dotColor;
    ctx.shadowBlur = 10;
    ctx.fillStyle = dotColor;
    ctx.beginPath();
    ctx.arc(clampedX, dotY, 4.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();

    ctx.strokeStyle = '#090A0D';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(clampedX, dotY, 4.5, 0, Math.PI * 2);
    ctx.stroke();

    // Update 5-row HUD directly on DOM
    const now = performance.now();
    const dtMs = now - lastFrameTsRef.current;
    lastFrameTsRef.current = now;
    const reduced =
      typeof window.matchMedia === 'function' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    hudPosRef.current = stepHudPosition(
      hudPosRef.current,
      clampedX,
      dotY,
      curVp,
      dtMs,
      reduced
    );
    const sigMove = (price - ea.spot) / Math.max(sigmaHorizonRef.current, 1e-6);
    updateHudDomDirect(
      hudRefs.current,
      hudPosRef.current,
      price,
      ea.spot,
      sigMove,
      ev.pnl_usd,
      ea.bpr
    );

    ctx.restore();
  }, []);

  const scheduleOverlay = useCallback(() => {
    if (overlayRafRef.current !== null) return;
    overlayRafRef.current = window.requestAnimationFrame(renderOverlayFrame);
  }, [renderOverlayFrame]);

  useEffect(() => {
    scheduleOverlay();
  }, [legs, holdDays, metric, pricingMode, viewMode, globalIvOffset, betaS, scheduleOverlay]);

  return (
    <div
      ref={containerRef}
      tabIndex={0}
      data-testid="payoff-stage"
      onPointerMove={(e) => {
        const rect = e.currentTarget.getBoundingClientRect();
        const x = e.clientX - rect.left;
        const y = e.clientY - rect.top;
        if (dragRef.current.dragging) {
          const plotW = Math.max(1, size.w - PAD_LEFT - PAD_RIGHT);
          const span = dragRef.current.startMax - dragRef.current.startMin;
          const dxPx = x - dragRef.current.startX;
          const dPrice = -(dxPx / plotW) * span;
          setPriceRange({
            min: dragRef.current.startMin + dPrice,
            max: dragRef.current.startMax + dPrice,
          });
        }
        pointerRef.current = { active: true, x, y };
        scheduleOverlay();
      }}
      onPointerDown={(e) => {
        const rect = e.currentTarget.getBoundingClientRect();
        dragRef.current = {
          dragging: true,
          startX: e.clientX - rect.left,
          startMin: priceRange.min,
          startMax: priceRange.max,
        };
      }}
      onPointerUp={() => {
        dragRef.current.dragging = false;
      }}
      onPointerLeave={() => {
        dragRef.current.dragging = false;
        pointerRef.current.active = false;
        scheduleOverlay();
      }}
      onDoubleClick={() => {
        const half = Math.max(spot * frontIv * Math.sqrt(frontT) * 3.2, spot * 0.04);
        setPriceRange({ min: spot - half, max: spot + half });
      }}
      onWheel={(e) => {
        e.preventDefault();
        const rect = e.currentTarget.getBoundingClientRect();
        const mouseX = e.clientX - rect.left;
        const next = applyCursorCenteredZoom(
          vpRef.current,
          mouseX,
          e.deltaY,
          spot * 0.01,
          spot * 1.2
        );
        setPriceRange({ min: next.minPrice, max: next.maxPrice });
      }}
      onKeyDown={(e) => {
        if (e.key === 'Escape') {
          pointerRef.current.active = false;
          scheduleOverlay();
        } else if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
          e.preventDefault();
          const stepPx =
            ((0.05 * sigmaHorizon) / Math.max(vp.maxPrice - vp.minPrice, 1e-6)) *
            (size.w - PAD_LEFT - PAD_RIGHT);
          const curX = pointerRef.current.active
            ? pointerRef.current.x
            : priceToX(spot, vp);
          pointerRef.current = {
            active: true,
            x: curX + (e.key === 'ArrowRight' ? stepPx : -stepPx),
            y: PAD_TOP + 60,
          };
          scheduleOverlay();
        }
      }}
      className="relative flex-1 min-h-0 select-none overflow-hidden outline-none"
    >
      <canvas
        ref={canvasBaseRef}
        className="absolute inset-0 h-full w-full"
      />
      <canvas
        ref={canvasOverlayRef}
        className="pointer-events-none absolute inset-0 h-full w-full"
      />

      {/* Strict 5-Row Liquid Glass Hover HUD (0 React commits on pointermove) */}
      <div
        ref={(el) => {
          hudRefs.current.container = el;
        }}
        data-testid="hover-hud"
        className="glass-elevated pointer-events-none absolute left-0 top-0 z-20 w-[196px] border-l-2 border-l-[#2EE59D] p-2.5 opacity-0 transition-opacity duration-75"
      >
        <div className="space-y-1 text-[11.5px]">
          <div data-testid="hud-row-price" className="flex items-baseline justify-between">
            <span className="text-[#A1A9B8]">Price</span>
            <span
              ref={(el) => {
                hudRefs.current.priceVal = el;
              }}
              className="num text-[15px] font-semibold text-[#F2F4F8]"
            >
              —
            </span>
          </div>
          <div data-testid="hud-row-move" className="flex items-baseline justify-between">
            <span className="text-[#A1A9B8]">Move</span>
            <span
              ref={(el) => {
                hudRefs.current.moveVal = el;
              }}
              className="num font-medium"
            >
              —
            </span>
          </div>
          <div data-testid="hud-row-sigma" className="flex items-center justify-between gap-2">
            <span className="text-[#A1A9B8]">σ move</span>
            <div className="flex items-center gap-1.5">
              <div className="relative h-1.5 w-[64px] rounded-full bg-white/10">
                <div
                  ref={(el) => {
                    hudRefs.current.sigmaTick = el;
                  }}
                  className="absolute top-1/2 h-2.5 w-1 -translate-x-1/2 -translate-y-1/2 rounded-full bg-[#F2B84B]"
                  style={{ left: '50%' }}
                />
              </div>
              <span
                ref={(el) => {
                  hudRefs.current.sigmaVal = el;
                }}
                className="num text-[#F2F4F8]"
              >
                —
              </span>
            </div>
          </div>
          <div data-testid="hud-row-pnl" className="flex items-baseline justify-between">
            <span className="text-[#A1A9B8]">P&amp;L</span>
            <span
              ref={(el) => {
                hudRefs.current.pnlVal = el;
              }}
              className="num font-semibold"
            >
              —
            </span>
          </div>
          <div data-testid="hud-row-ret" className="flex items-baseline justify-between">
            <span className="text-[#A1A9B8]">Return</span>
            <span
              ref={(el) => {
                hudRefs.current.retVal = el;
              }}
              className="num text-[11px]"
            >
              —
            </span>
          </div>
        </div>
      </div>

      {/* Floating Glass Scrubber Pill */}
      <div
        onPointerDown={(e) => e.stopPropagation()}
        className="glass-elevated absolute bottom-2 left-1/2 z-20 flex -translate-x-1/2 items-center gap-3 rounded-full px-3.5 py-1.5 text-[11.5px]"
      >
        <button
          type="button"
          onClick={() => {
            if (holdDays >= maxHoldDays) onChangeHoldDays(0);
            setIsPlaying((p) => !p);
          }}
          aria-label={isPlaying ? 'Pause time' : 'Play time'}
          className="glass-btn !h-6 !w-6 !p-0"
        >
          {isPlaying ? <Pause className="h-3 w-3" /> : <Play className="h-3 w-3" />}
        </button>

        <div className="flex items-center gap-2">
          <span className="text-[#A1A9B8]">Time</span>
          <input
            type="range"
            min={0}
            max={Math.max(1, maxHoldDays)}
            step={0.5}
            value={holdDays}
            onChange={(e) => onChangeHoldDays(parseFloat(e.target.value))}
            className="w-28 accent-[#60B4FF]"
          />
          <button
            type="button"
            onClick={() => onChangeHoldDays(bestHoldDays)}
            className="num text-[#F2F4F8] hover:text-[#2EE59D] cursor-pointer"
            title="Jump to optimal exit"
          >
            {holdDays.toFixed(1)}d
          </button>
        </div>

        <button
          type="button"
          onClick={() =>
            onChangeSigmaMode(sigmaMode === 'cone' ? 'remaining' : 'cone')
          }
          className="glass-btn !h-6 !px-2 text-[11px]"
          title="Toggle Cone vs Remaining σ band"
        >
          {sigmaMode === 'cone' ? 'Cone' : 'Rem'}
        </button>

        <div className="hidden lg:flex items-center gap-1.5">
          <span className="text-[#A1A9B8]">IV</span>
          <input
            type="range"
            min={-0.15}
            max={0.15}
            step={0.005}
            value={globalIvOffset}
            onChange={(e) => onChangeGlobalIvOffset(parseFloat(e.target.value))}
            className="w-16 accent-[#2EE59D]"
          />
          <span className="num w-10 text-right text-[#F2F4F8]">
            {fmtSigned(globalIvOffset * 100, 1, '', '%')}
          </span>
        </div>

        <div className="hidden lg:flex items-center gap-1.5">
          <span className="text-[#A1A9B8]">β</span>
          <input
            type="range"
            min={-2.0}
            max={0.5}
            step={0.1}
            value={betaS}
            onChange={(e) => onChangeBetaS(parseFloat(e.target.value))}
            className="w-14 accent-[#F2B84B]"
          />
          <span className="num w-8 text-right text-[#F2F4F8]">
            {betaS.toFixed(1)}
          </span>
        </div>

        <button
          type="button"
          onClick={() => {
            onChangeGlobalIvOffset(0);
            onChangeBetaS(-0.8);
            onChangeHoldDays(bestHoldDays);
          }}
          aria-label="Reset chart parameters"
          className="text-[#6E7687] hover:text-[#F2F4F8] cursor-pointer"
        >
          <RotateCcw className="h-3.5 w-3.5" />
        </button>
      </div>
    </div>
  );
};
