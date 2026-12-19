/**
 * Exact TypeScript mirror of backend/pricing.py, backend/clock.py, and backend/bpr.py
 * for 60 FPS canvas evaluation & strict Python<->TS numerical parity.
 */

export const CONTRACT_MULT = 100.0;
export const FEE_PER_CONTRACT_SIDE = 1.50;
export const PHI_MILP_ENTRY = 0.75;
export const PHI_MILP_EXIT = 0.50;
export const PHI_UI = 0.25;
export const TRADING_DAYS_PER_YEAR = 252.0;
export const CALENDAR_DAYS_PER_YEAR = 365.0;
export const STANDARD_SESSION_MINUTES = 390.0;

const INV_SQRT_2 = 1.0 / Math.SQRT2;
const INV_SQRT_2PI = 1.0 / Math.sqrt(2.0 * Math.PI);

export type OptionType = 'C' | 'P';
export type PricingMode = 'realistic' | 'optionstrat';
export type SigmaBandMode = 'cone' | 'remaining';

export interface SessionInfo {
  date: string;
  open_iso: string;
  close_iso: string;
  weight: number;
}

export interface Greeks7 {
  price: number;
  delta: number;         // spot delta (delta_f * F / S)
  delta_f: number;       // forward delta
  gamma: number;
  theta_per_td: number;
  vega: number;
  weighted_vega: number;
  volga: number;
  vanna: number;
}

export interface EvalLeg {
  strike: number;
  option_type: OptionType;
  qty: number;           // signed integer
  bid: number;
  ask: number;
  mid: number;
  iv: number;
  forward: number;
  carry: number;
  t_tr: number;
  t_cal: number;
  skew_slope: number;
  exp_atm_iv: number;
  expiration: string;
  iv_offset?: number;
  enabled?: boolean;
}

/**
 * High-precision erfc(x) (~1e-15 accuracy) via Taylor series (|x| < 3) and continued fraction (|x| >= 3).
 */
export function erfcExact(x: number): number {
  const ax = Math.abs(x);
  if (ax > 26.0) return x > 0 ? 0.0 : 2.0;

  let res: number;
  if (ax < 3.0) {
    // erf(ax) = (2/sqrt(pi)) * sum_{n=0}^\infty (-1)^n * ax^(2n+1) / (n! * (2n+1))
    // Using alternating series with x < 3 converges to 1e-16 in <= 40 terms
    let term = ax;
    let sum = term;
    const x2 = ax * ax;
    for (let n = 1; n <= 45; n++) {
      term *= (-x2) / n;
      const add = term / (2 * n + 1);
      sum += add;
      if (Math.abs(add) < 1e-16 * Math.abs(sum)) break;
    }
    const erfVal = sum * (2.0 / Math.sqrt(Math.PI));
    res = 1.0 - erfVal;
  } else {
    // Continued fraction for erfc(ax): exp(-ax^2) / sqrt(pi) * 1/(ax + 1/2/(ax + 2/2/(ax + ...)))
    const x2 = ax * ax;
    let cf = ax + 25.0 / ax;
    for (let k = 24; k >= 1; k--) {
      cf = ax + (0.5 * k) / cf;
    }
    res = Math.exp(-x2) / (Math.sqrt(Math.PI) * cf);
  }

  return x < 0 ? 2.0 - res : res;
}

export function normCdf(x: number): number {
  return 0.5 * erfcExact(-x * INV_SQRT_2);
}

export function normPdf(x: number): number {
  return INV_SQRT_2PI * Math.exp(-0.5 * x * x);
}

export function tauTradingFromSessions(
  t0Iso: string,
  t1Iso: string,
  sessions: SessionInfo[],
): number {
  const a = Date.parse(t0Iso);
  const b = Date.parse(t1Iso);
  if (!Number.isFinite(a) || !Number.isFinite(b) || b <= a) return 0.0;

  let totalMinutes = 0.0;
  for (const s of sessions) {
    const sOpen = Date.parse(s.open_iso);
    const sClose = Date.parse(s.close_iso);
    if (!Number.isFinite(sOpen) || !Number.isFinite(sClose)) continue;
    const ovStart = Math.max(a, sOpen);
    const ovEnd = Math.min(b, sClose);
    if (ovEnd > ovStart) {
      totalMinutes += (ovEnd - ovStart) / 60000.0;
    }
  }
  return totalMinutes / (STANDARD_SESSION_MINUTES * TRADING_DAYS_PER_YEAR);
}

export function execPrice(
  bid: number,
  ask: number,
  mid: number | null | undefined,
  side: 1 | -1 | 'buy' | 'sell',
  phi: number,
): number {
  const m = mid == null ? 0.5 * (bid + ask) : mid;
  const hs = 0.5 * Math.max(0.0, ask - bid);
  const isBuy = side === 1 || side === 'buy';
  return isBuy ? m + phi * hs : m - phi * hs;
}

export function computeRollingSigma(
  spot: number,
  ivAtm: number,
  tTrYears: number,
  mode: SigmaBandMode = 'cone',
  totalHorizonTrYears = 0.0,
): number {
  const t = mode === 'remaining' ? Math.max(0.0, totalHorizonTrYears - tTrYears) : Math.max(0.0, tTrYears);
  return spot * ivAtm * Math.sqrt(t);
}

export function black76Price(
  f: number,
  k: number,
  tTr: number,
  tCal: number,
  r: number,
  sigma: number,
  optType: OptionType,
): number {
  const df = Math.exp(-r * Math.max(tCal, 0.0));
  if (tTr <= 1e-9 || sigma <= 1e-9) {
    const intr = optType === 'C' ? Math.max(f - k, 0.0) : Math.max(k - f, 0.0);
    return df * intr;
  }
  const sqrtT = Math.sqrt(tTr);
  const volSqrtT = sigma * sqrtT;
  const d1 = (Math.log(f / k) + 0.5 * sigma * sigma * tTr) / volSqrtT;
  const d2 = d1 - volSqrtT;
  if (optType === 'C') {
    return df * (f * normCdf(d1) - k * normCdf(d2));
  }
  return df * (k * normCdf(-d2) - f * normCdf(-d1));
}

export function black76Greeks(
  f: number,
  s: number,
  k: number,
  tTr: number,
  tCal: number,
  r: number,
  sigma: number,
  optType: OptionType,
): Greeks7 {
  const df = Math.exp(-r * Math.max(tCal, 0.0));
  const fOverS = f / Math.max(s, 1e-9);
  if (tTr <= 1e-9 || sigma <= 1e-9) {
    const price = black76Price(f, k, tTr, tCal, r, sigma, optType);
    let deltaF = 0.0;
    if (optType === 'C') {
      deltaF = f > k ? df : f < k ? 0.0 : 0.5 * df;
    } else {
      deltaF = f < k ? -df : f > k ? 0.0 : -0.5 * df;
    }
    return {
      price,
      delta: deltaF * fOverS,
      delta_f: deltaF,
      gamma: 0.0,
      theta_per_td: 0.0,
      vega: 0.0,
      weighted_vega: 0.0,
      volga: 0.0,
      vanna: 0.0,
    };
  }

  const sqrtT = Math.sqrt(tTr);
  const volSqrtT = sigma * sqrtT;
  const d1 = (Math.log(f / k) + 0.5 * sigma * sigma * tTr) / volSqrtT;
  const d2 = d1 - volSqrtT;
  const pdfD1 = normPdf(d1);

  let price: number;
  let deltaF: number;
  if (optType === 'C') {
    const nd1 = normCdf(d1);
    const nd2 = normCdf(d2);
    price = df * (f * nd1 - k * nd2);
    deltaF = df * nd1;
  } else {
    const nmd1 = normCdf(-d1);
    const nmd2 = normCdf(-d2);
    price = df * (k * nmd2 - f * nmd1);
    deltaF = -df * nmd1;
  }

  const gamma = (df * pdfD1) / (f * volSqrtT);
  const vega = 0.01 * df * f * pdfD1 * sqrtT;
  const wVega =
    vega * Math.sqrt((30.0 / TRADING_DAYS_PER_YEAR) / Math.max(tTr, 1.0 / TRADING_DAYS_PER_YEAR));
  const thetaPerTd =
    -(df * f * pdfD1 * sigma) / (2.0 * TRADING_DAYS_PER_YEAR * sqrtT) +
    (r * price) / CALENDAR_DAYS_PER_YEAR;
  const volga = 0.0001 * df * f * pdfD1 * sqrtT * ((d1 * d2) / sigma);
  const vanna = -0.01 * df * pdfD1 * (d2 / sigma) * fOverS;

  return {
    price,
    delta: deltaF * fOverS,
    delta_f: deltaF,
    gamma,
    theta_per_td: thetaPerTd,
    vega,
    weighted_vega: wVega,
    volga,
    vanna,
  };
}

function interpTotalVar(expTTr: number[], expAtmIv: number[], tQuery: number): number {
  if (tQuery <= 0.0 || expTTr.length === 0) return 0.0;
  const pairs = expTTr
    .map((t, i) => ({ t, v: expAtmIv[i] * expAtmIv[i] * t, iv: expAtmIv[i] }))
    .sort((a, b) => a.t - b.t);
  const ts = [0.0, ...pairs.map((p) => p.t)];
  const vs = [0.0, ...pairs.map((p) => p.v)];
  if (tQuery <= ts[ts.length - 1]) {
    for (let i = 0; i < ts.length - 1; i++) {
      if (tQuery >= ts[i] && tQuery <= ts[i + 1]) {
        const span = ts[i + 1] - ts[i];
        if (span <= 1e-12) return vs[i];
        const w = (tQuery - ts[i]) / span;
        return vs[i] + w * (vs[i + 1] - vs[i]);
      }
    }
  }
  const last = pairs[pairs.length - 1];
  return last.v + last.iv * last.iv * (tQuery - last.t);
}

export function computeTwoWayAtmRatio(
  expTTr: number[],
  expAtmIv: number[],
  targetTTr: number,
  tauHTr: number,
): number {
  if (tauHTr <= 1e-12 || targetTTr <= tauHTr + 1e-9 || expTTr.length === 0) {
    return 1.0;
  }
  const vTarget = interpTotalVar(expTTr, expAtmIv, targetTTr);
  const vH = interpTotalVar(expTTr, expAtmIv, tauHTr);
  const dtRem = targetTTr - tauHTr;
  const vFwd = Math.max(vTarget - vH, 0.04 * 0.04 * dtRem);
  const iv0 = Math.sqrt(Math.max(vTarget, 1e-12) / targetTTr);
  const ivFwd = Math.sqrt(vFwd / dtRem);
  const ratio = ivFwd / Math.max(iv0, 1e-6);
  return Math.max(0.5, Math.min(2.0, ratio));
}

export interface PointEvaluation {
  pnl_usd: number;
  delta: number;
  gamma: number;
  theta_per_td: number;
  vega: number;
  weighted_vega: number;
  volga: number;
  vanna: number;
}

export function evaluatePositionAtPoint(
  legs: EvalLeg[],
  spotQuery: number,
  s0: number,
  hDays: number,
  rate: number,
  expTTr: number[],
  expAtmIv: number[],
  mode: PricingMode = 'realistic',
  betaS = -0.8,
  eta = 0.0,
  globalIvOffset = 0.0,
  phiEntry = PHI_UI,
  phiExit = PHI_UI,
  feePerSide = FEE_PER_CONTRACT_SIDE,
): PointEvaluation {
  const isOptStrat = mode === 'optionstrat';
  const effPhiEntry = isOptStrat ? 0.0 : phiEntry;
  const effPhiExit = isOptStrat ? 0.0 : phiExit;
  const effFee = isOptStrat ? 0.0 : feePerSide;
  const effBeta = isOptStrat ? 0.0 : betaS;
  const effEta = isOptStrat ? 0.0 : eta;

  const tauHTr = Math.max(0.0, hDays) / TRADING_DAYS_PER_YEAR;
  let frontLeg: EvalLeg | null = null;
  for (const leg of legs) {
    if (leg.enabled === false || leg.qty === 0) continue;
    if (frontLeg === null || leg.t_tr < frontLeg.t_tr) {
      frontLeg = leg;
    }
  }
  const calPerTr =
    frontLeg !== null && frontLeg.t_tr > 1e-9 && frontLeg.t_cal > 0
      ? frontLeg.t_cal / frontLeg.t_tr
      : 1.0;
  const tauHCal = tauHTr * calPerTr;
  const lMove = Math.log(Math.max(spotQuery, 1e-9) / Math.max(s0, 1e-9));

  let pnlUsd = 0.0;
  let netDelta = 0.0;
  let netGamma = 0.0;
  let netTheta = 0.0;
  let netVega = 0.0;
  let netWVega = 0.0;
  let netVolga = 0.0;
  let netVanna = 0.0;

  for (const leg of legs) {
    if (leg.enabled === false || leg.qty === 0) continue;
    const q = leg.qty;
    const tRemTr = Math.max(0.0, leg.t_tr - tauHTr);
    const tRemCal = Math.max(0.0, leg.t_cal - tauHCal);
    const fwdZ = (leg.forward * spotQuery) / (s0 * Math.exp(leg.carry * tauHCal));

    const ratio = isOptStrat ? 1.0 : computeTwoWayAtmRatio(expTTr, expAtmIv, leg.t_tr, tauHTr);
    const ivRaw =
      leg.iv * ratio -
      effEta * leg.skew_slope * lMove +
      effBeta * lMove +
      (leg.iv_offset ?? 0.0) +
      globalIvOffset;
    const iv = Math.max(0.04, Math.min(2.5, ivRaw));

    const g = black76Greeks(fwdZ, spotQuery, leg.strike, tRemTr, tRemCal, rate, iv, leg.option_type);
    const hs = 0.5 * Math.max(0.0, leg.ask - leg.bid);

    if (q > 0) {
      const entryP = execPrice(leg.bid, leg.ask, leg.mid, 1, effPhiEntry);
      const cost = CONTRACT_MULT * entryP + CONTRACT_MULT * effPhiExit * hs + 2.0 * effFee;
      pnlUsd += q * (CONTRACT_MULT * g.price - cost);
    } else {
      const sellP = execPrice(leg.bid, leg.ask, leg.mid, -1, effPhiEntry);
      const net = CONTRACT_MULT * sellP - CONTRACT_MULT * effPhiExit * hs - 2.0 * effFee;
      pnlUsd += -q * (net - CONTRACT_MULT * g.price);
    }

    netDelta += q * CONTRACT_MULT * g.delta;
    netGamma += q * CONTRACT_MULT * g.gamma;
    netTheta += q * CONTRACT_MULT * g.theta_per_td;
    netVega += q * CONTRACT_MULT * g.vega;
    netWVega += q * CONTRACT_MULT * g.weighted_vega;
    netVolga += q * CONTRACT_MULT * g.volga;
    netVanna += q * CONTRACT_MULT * g.vanna;
  }

  return {
    pnl_usd: pnlUsd,
    delta: netDelta,
    gamma: netGamma,
    theta_per_td: netTheta,
    vega: netVega,
    weighted_vega: netWVega,
    volga: netVolga,
    vanna: netVanna,
  };
}

export function evaluateStructureBpr(
  legs: EvalLeg[],
  s0: number,
  rate: number,
  e1Expiration: string,
  model: 'conservative' | 'regt_intrinsic' = 'conservative',
  phiEntry = PHI_UI,
  phiExit = PHI_UI,
  feePerSide = FEE_PER_CONTRACT_SIDE,
  bprMin = 250.0,
): number {
  const active = legs.filter((l) => l.enabled !== false && l.qty !== 0);
  if (active.length === 0) return bprMin;

  let debit = 0.0;
  for (const leg of active) {
    if (leg.qty > 0) {
      const ep = execPrice(leg.bid, leg.ask, leg.mid, 1, phiEntry);
      debit += leg.qty * (CONTRACT_MULT * ep + feePerSide);
    } else {
      const sp = execPrice(leg.bid, leg.ask, leg.mid, -1, phiEntry);
      debit -= -leg.qty * (CONTRACT_MULT * sp - feePerSide);
    }
  }

  let best = Math.max(bprMin, debit);

  const strikes = active.map((l) => l.strike);
  const gIntr = Array.from(
    new Set([
      ...strikes,
      0.01,
      0.4 * s0,
      0.7 * s0,
      s0,
      1.3 * s0,
      1.7 * s0,
      2.5 * s0,
    ]),
  );

  for (const spotJ of gIntr) {
    let intrSum = 0.0;
    for (const leg of active) {
      const intr =
        leg.option_type === 'C' ? Math.max(spotJ - leg.strike, 0.0) : Math.max(leg.strike - spotJ, 0.0);
      intrSum += leg.qty * intr;
    }
    const req = debit - CONTRACT_MULT * intrSum;
    if (req > best) best = req;
  }

  if (model === 'conservative') {
    const e1Leg = active.find((l) => l.expiration === e1Expiration) ?? active[0];
    const tauE1Tr = Math.min(...active.map((l) => l.t_tr));
    const tauE1Cal = Math.min(...active.map((l) => l.t_cal));
    const e1Tr = e1Leg ? e1Leg.t_tr : tauE1Tr;
    const e1Cal = e1Leg ? e1Leg.t_cal : tauE1Cal;

    const gStressSet = new Set<number>(strikes);
    for (let i = 0; i < 65; i++) {
      gStressSet.add(0.55 * s0 + ((1.45 - 0.55) * s0 * i) / 64);
    }
    const shocks = [-0.05, 0.0, 0.08];

    for (const spotJ of gStressSet) {
      for (const dSig of shocks) {
        let pnl = 0.0;
        for (const leg of active) {
          const tRemTr = Math.max(0.0, leg.t_tr - e1Tr);
          const tRemCal = Math.max(0.0, leg.t_cal - e1Cal);
          const fwdJ = (leg.forward * spotJ) / (s0 * Math.exp(leg.carry * e1Cal));
          const ivJ = Math.max(0.04, Math.min(2.5, leg.iv + dSig));
          const val = CONTRACT_MULT * black76Price(fwdJ, leg.strike, tRemTr, tRemCal, rate, ivJ, leg.option_type);
          const hs = 0.5 * Math.max(0.0, leg.ask - leg.bid);
          if (leg.qty > 0) {
            const ep = execPrice(leg.bid, leg.ask, leg.mid, 1, phiEntry);
            pnl += leg.qty * (val - (CONTRACT_MULT * ep + CONTRACT_MULT * phiExit * hs + 2.0 * feePerSide));
          } else {
            const sp = execPrice(leg.bid, leg.ask, leg.mid, -1, phiEntry);
            pnl += -leg.qty * (CONTRACT_MULT * sp - CONTRACT_MULT * phiExit * hs - 2.0 * feePerSide - val);
          }
        }
        if (-pnl > best) best = -pnl;
      }
    }
  }

  return best;
}
