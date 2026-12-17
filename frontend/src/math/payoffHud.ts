export interface HudDomRefs {
  container: HTMLDivElement | null;
  priceVal: HTMLSpanElement | null;
  moveVal: HTMLSpanElement | null;
  sigmaVal: HTMLSpanElement | null;
  sigmaTick: HTMLDivElement | null;
  pnlVal: HTMLSpanElement | null;
  retVal: HTMLSpanElement | null;
}

export interface ViewportTransform {
  minPrice: number;
  maxPrice: number;
  minY: number;
  maxY: number;
  padLeft: number;
  padRight: number;
  padTop: number;
  padBottom: number;
  cssWidth: number;
  cssHeight: number;
}

export function priceToX(price: number, vp: ViewportTransform): number {
  const plotW = vp.cssWidth - vp.padLeft - vp.padRight;
  return vp.padLeft + ((price - vp.minPrice) / Math.max(vp.maxPrice - vp.minPrice, 1e-6)) * plotW;
}

export function xToPrice(x: number, vp: ViewportTransform): number {
  const plotW = vp.cssWidth - vp.padLeft - vp.padRight;
  const frac = (x - vp.padLeft) / Math.max(plotW, 1);
  return vp.minPrice + frac * (vp.maxPrice - vp.minPrice);
}

export function yValToPx(yVal: number, vp: ViewportTransform): number {
  const plotH = vp.cssHeight - vp.padTop - vp.padBottom;
  const frac = (yVal - vp.minY) / Math.max(vp.maxY - vp.minY, 1e-6);
  return vp.padTop + (1.0 - frac) * plotH;
}

export function fmtSigned(v: number, decimals = 0, prefix = '', suffix = ''): string {
  const absStr = Math.abs(v).toLocaleString('en-US', {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
  if (v < -1e-9) return `\u2212${prefix}${absStr}${suffix}`;
  if (v > 1e-9) return `+${prefix}${absStr}${suffix}`;
  return `${prefix}${absStr}${suffix}`;
}

export function stepHudPosition(
  cur: { x: number; y: number },
  mouseX: number,
  mouseY: number,
  vp: ViewportTransform,
  dtMs: number,
  reducedMotion: boolean
): { x: number; y: number } {
  const hudW = 196;
  const hudH = 124;
  const flipLeft = mouseX > vp.padLeft + 0.68 * (vp.cssWidth - vp.padLeft - vp.padRight);
  const targetX = Math.max(
    vp.padLeft + 8,
    Math.min(vp.cssWidth - vp.padRight - hudW - 8, flipLeft ? mouseX - hudW - 14 : mouseX + 14)
  );
  const targetY = Math.max(
    vp.padTop + 8,
    Math.min(vp.cssHeight - vp.padBottom - hudH - 8, mouseY - hudH * 0.45)
  );

  if (reducedMotion || Math.hypot(targetX - cur.x, targetY - cur.y) < 0.1) {
    return { x: targetX, y: targetY };
  }
  const alpha = 1.0 - Math.exp(-Math.min(dtMs, 50) / 40.0);
  return {
    x: cur.x + (targetX - cur.x) * alpha,
    y: cur.y + (targetY - cur.y) * alpha,
  };
}

export function updateHudDomDirect(
  refs: HudDomRefs,
  pos: { x: number; y: number },
  price: number,
  spot: number,
  sigmaMove: number,
  pnlUsd: number,
  bpr: number
): void {
  const el = refs.container;
  if (!el) return;
  const pctMove = ((price - spot) / Math.max(spot, 1e-6)) * 100.0;
  const retPct = (pnlUsd / Math.max(bpr, 1.0)) * 100.0;
  const isPos = pnlUsd >= 0;
  const color = isPos ? 'var(--profit)' : 'var(--loss)';

  el.style.opacity = '1';
  el.style.transform = `translate3d(${pos.x.toFixed(1)}px, ${pos.y.toFixed(1)}px, 0)`;
  el.style.borderLeftColor = color;

  if (refs.priceVal) {
    refs.priceVal.textContent = price.toLocaleString('en-US', {
      minimumFractionDigits: 1,
      maximumFractionDigits: 1,
    });
  }
  if (refs.moveVal) {
    refs.moveVal.textContent = fmtSigned(pctMove, 2, '', '%');
    refs.moveVal.style.color = pctMove >= 0 ? 'var(--profit)' : 'var(--loss)';
  }
  if (refs.sigmaVal) {
    refs.sigmaVal.textContent = fmtSigned(sigmaMove, 2, '', '\u03c3');
  }
  if (refs.sigmaTick) {
    const clamped = Math.max(-3.0, Math.min(3.0, sigmaMove));
    const pct = ((clamped + 3.0) / 6.0) * 100.0;
    refs.sigmaTick.style.left = `${pct.toFixed(1)}%`;
  }
  if (refs.pnlVal) {
    refs.pnlVal.textContent = fmtSigned(pnlUsd, 0, '$', '');
    refs.pnlVal.style.color = color;
  }
  if (refs.retVal) {
    refs.retVal.textContent = `${fmtSigned(retPct, 1, '', '%')} of BPR`;
    refs.retVal.style.color = color;
  }
}

export function applyCursorCenteredZoom(
  vp: ViewportTransform,
  mouseX: number,
  wheelDeltaY: number,
  minSpan: number,
  maxSpan: number
): { minPrice: number; maxPrice: number } {
  const anchorPrice = xToPrice(mouseX, vp);
  const factor = wheelDeltaY > 0 ? 1.12 : 1 / 1.12;
  const oldSpan = vp.maxPrice - vp.minPrice;
  const newSpan = Math.max(minSpan, Math.min(maxSpan, oldSpan * factor));
  const frac = (anchorPrice - vp.minPrice) / Math.max(oldSpan, 1e-6);
  return {
    minPrice: anchorPrice - frac * newSpan,
    maxPrice: anchorPrice + (1.0 - frac) * newSpan,
  };
}
