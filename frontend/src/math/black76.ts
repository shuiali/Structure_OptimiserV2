/**
 * Exact TypeScript mirror of backend/pricing.py for 60 FPS zero-lag sliders & live Leg Editor.
 *
 * Implements:
 * - Implied-Forward Black-76 pricing & analytical Greeks (incl. Weighted Vega & Volga/Vomma)
 * - Strict Two-Way ATM Forward-Variance Conservation (Realistic Mode)
 * - OptionStrat Match Mode (atm_ratio = 1.0, beta = 0.0, mid fills, zero exit drag)
 * - Canonical ±4σ Fat-Tailed Skewed Student-t (df=5) VRP metrics, ATM buffer & exit triggers
 */

export const CONTRACT_MULT = 100.0;
export const ROUND_TRIP_FEE_PER_CONTRACT = 3.0;
export const SLIPPAGE_BID_ASK_FRAC = 0.25;

const INV_SQRT_2 = 1.0 / Math.SQRT2;
const INV_SQRT_2PI = 1.0 / Math.sqrt(2.0 * Math.PI);

export type OptionType = 'C' | 'P';

export interface OptionContract {
  symbol: string;
  streamer_symbol: string;
  expiration: string;
  dte: number;
  strike: number;
  option_type: OptionType;
  bid: number;
  ask: number;
  mid: number;
  iv: number;
  forward: number;
  exp_atm_iv: number;
  delta: number;
  gamma: number;
  theta: number;
  vega: number;
  weighted_vega: number;
  volga: number;
  open_interest: number;
  volume?: number;
  multiplier?: number;
}

export interface ExpirationSlice {
  expiration: string;
  dte: number;
  t_years: number;
  forward: number;
  atm_iv: number;
  contracts: OptionContract[];
}

export interface DiscreteDividend {
  after_expiration: string;
  before_expiration: string;
  after_dte: number;
  before_dte: number;
  amount: number;
}

export interface ChainSnapshot {
  symbol: string;
  source: 'LIVE' | 'SYNTHETIC_CONTANGO' | 'SYNTHETIC_BACKWARDATION' | string;
  raw_spot: number;
  effective_spot: number;
  spot_anchored: boolean;
  anchor_reason: string | null;
  market_open: boolean;
  as_of_et: string;
  risk_free_rate: number;
  carry_rate: number;
  discrete_dividends: DiscreteDividend[];
  expirations: ExpirationSlice[];
}

export interface Leg {
  symbol: string;
  streamer_symbol?: string;
  expiration: string;
  dte: number;
  strike: number;
  option_type: OptionType;
  qty: number;
  bid: number;
  ask: number;
  mid: number;
  entry_price: number;
  iv: number;
  iv_offset: number;
  forward: number;
  exp_atm_iv: number;
  delta: number;
  gamma: number;
  theta: number;
  vega: number;
  weighted_vega: number;
  volga: number;
  open_interest?: number;
  enabled: boolean;
}

export interface StructureChecks {
  defined_risk: boolean;
  positive_ev: boolean;
  centered_buffer: boolean;
  dual_iv_survival: boolean;
  liquidity: boolean;
}

export interface StructureMetrics {
  badge: 'PASS' | 'WARN' | 'FAIL';
  checks: StructureChecks;
  capital: number;
  net_debit: number;
  total_cost: number;
  vrp_ev: number;
  roc_pct: number;
  win_prob: number;
  atm_pnl_iv_m3: number;
  atm_pnl_iv_0: number;
  atm_pnl_iv_p3: number;
  downside_buf_sd: number;
  upside_buf_sd: number;
  sym_buf_sd: number;
  downside_buf_pct: number;
  upside_buf_pct: number;
  downside_open: boolean;
  upside_open: boolean;
  be_down: number | null;
  be_up: number | null;
  lower_exit_trigger: number | null;
  upper_exit_trigger: number | null;
  net_delta: number;
  net_gamma: number;
  net_theta: number;
  net_vega: number;
  net_weighted_vega: number;
  net_volga: number;
  front_dte: number;
  front_atm_iv: number;
  hold_days: number;
  sigma_move_imp: number;
}

export interface StructureCandidate {
  id: string;
  name: string;
  family: string;
  legs: Leg[];
  metrics: StructureMetrics;
}

export interface GreeksResult {
  price: number;
  delta: number;
  gamma: number;
  thetaDay: number;
  vega: number;
  weightedVega: number;
  volga: number;
}

export interface EvalPoint {
  spot: number;
  pnl: number;
  pnlPct: number;
  delta: number;
  gamma: number;
  theta: number;
  vega: number;
  weightedVega: number;
  volga: number;
}

export interface EvalParams {
  S0: number;
  r: number;
  carryRate: number;
  frontDte: number;
  frontAtmIv: number;
  daysForward: number;
  beta: number;
  globalIvOffset: number;
  optionstratMode: boolean;
  capital: number;
}

/** High-accuracy erf (Abramowitz & Stegun 7.1.26, max err < 1.5e-7). */
export function erf(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1.0 / (1.0 + 0.3275911 * ax);
  const y =
    1.0 -
    ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) *
      t *
      Math.exp(-ax * ax);
  return sign * y;
}

export function normCdf(x: number): number {
  return 0.5 * (1.0 + erf(x * INV_SQRT_2));
}

export function normPdf(x: number): number {
  return INV_SQRT_2PI * Math.exp(-0.5 * x * x);
}

export function black76Price(
  F: number,
  K: number,
  T: number,
  r: number,
  sigma: number,
  optType: OptionType
): number {
  if (F <= 0 || K <= 0) return 0;
  const df = Math.exp(-r * Math.max(T, 0));
  if (T <= 1e-9 || sigma <= 1e-9) {
    const intrinsic = optType === 'C' ? Math.max(F - K, 0) : Math.max(K - F, 0);
    return df * intrinsic;
  }
  const sqrtT = Math.sqrt(T);
  const volSqrtT = sigma * sqrtT;
  const d1 = (Math.log(F / K) + 0.5 * sigma * sigma * T) / volSqrtT;
  const d2 = d1 - volSqrtT;
  if (optType === 'C') {
    return df * (F * normCdf(d1) - K * normCdf(d2));
  }
  return df * (K * normCdf(-d2) - F * normCdf(-d1));
}

export function black76Greeks(
  F: number,
  S: number,
  K: number,
  T: number,
  dte: number,
  r: number,
  sigma: number,
  optType: OptionType
): GreeksResult {
  if (F <= 0 || S <= 0 || K <= 0) {
    return { price: 0, delta: 0, gamma: 0, thetaDay: 0, vega: 0, weightedVega: 0, volga: 0 };
  }
  const df = Math.exp(-r * Math.max(T, 0));
  if (T <= 1e-9 || sigma <= 1e-9) {
    const fOverS = F / S;
    if (optType === 'C') {
      const intr = Math.max(F - K, 0);
      const delta = F > K ? df * fOverS : F === K ? 0.5 * df * fOverS : 0;
      return { price: df * intr, delta, gamma: 0, thetaDay: 0, vega: 0, weightedVega: 0, volga: 0 };
    }
    const intr = Math.max(K - F, 0);
    const delta = F < K ? -df * fOverS : F === K ? -0.5 * df * fOverS : 0;
    return { price: df * intr, delta, gamma: 0, thetaDay: 0, vega: 0, weightedVega: 0, volga: 0 };
  }

  const sqrtT = Math.sqrt(T);
  const volSqrtT = sigma * sqrtT;
  const d1 = (Math.log(F / K) + 0.5 * sigma * sigma * T) / volSqrtT;
  const d2 = d1 - volSqrtT;
  const pdfD1 = normPdf(d1);
  const fOverS = F / S;
  const carry = Math.log(Math.max(fOverS, 1e-9)) / T;
  const q = r - carry;

  let price: number;
  let delta: number;
  let thetaAnnual: number;

  if (optType === 'C') {
    const nd1 = normCdf(d1);
    const nd2 = normCdf(d2);
    price = df * (F * nd1 - K * nd2);
    delta = df * nd1 * fOverS;
    thetaAnnual = (-df * F * pdfD1 * sigma) / (2.0 * sqrtT) + q * df * F * nd1 - r * df * K * nd2;
  } else {
    const nmd1 = normCdf(-d1);
    const nmd2 = normCdf(-d2);
    price = df * (K * nmd2 - F * nmd1);
    delta = -df * nmd1 * fOverS;
    thetaAnnual = (-df * F * pdfD1 * sigma) / (2.0 * sqrtT) - q * df * F * nmd1 + r * df * K * nmd2;
  }

  const gamma = ((df * pdfD1) / (F * volSqrtT)) * (fOverS * fOverS);
  const vega = 0.01 * df * F * pdfD1 * sqrtT;
  const weightedVega = vega * Math.sqrt(30.0 / Math.max(dte, 1.0));
  const volga = (vega * d1 * d2) / Math.max(sigma, 1e-6);
  const thetaDay = thetaAnnual / 365.0;

  return { price, delta, gamma, thetaDay, vega, weightedVega, volga };
}

export function computeTwoWayAtmRatio(
  legDte: number,
  frontDte: number,
  daysForward: number,
  frontAtmIv: number,
  backAtmIv: number
): number {
  if (daysForward <= 1e-9 || legDte <= frontDte + 1e-9) return 1.0;
  const Tj = legDte / 365.0;
  const Trem = (legDte - daysForward) / 365.0;
  if (Trem <= 1e-9 || backAtmIv <= 1e-9) return 1.0;
  const dtFront = Math.min(daysForward, frontDte) / 365.0;
  const varRemAtm = Math.max(
    backAtmIv * backAtmIv * Tj - frontAtmIv * frontAtmIv * dtFront,
    0.5 * backAtmIv * (0.5 * backAtmIv) * Trem
  );
  const ratio = Math.sqrt(varRemAtm / Trem) / backAtmIv;
  return Math.max(0.5, Math.min(1.85, ratio));
}

export function projectLegIv(
  ivJ: number,
  legDte: number,
  frontDte: number,
  daysForward: number,
  frontAtmIv: number,
  backAtmIv: number,
  Seval: number,
  S0: number,
  beta: number,
  globalIvOffset: number,
  legIvOffset: number,
  optionstratMode: boolean
): number {
  if (optionstratMode) {
    return Math.max(0.04, Math.min(2.5, ivJ + globalIvOffset + legIvOffset));
  }
  const atmRatio = computeTwoWayAtmRatio(legDte, frontDte, daysForward, frontAtmIv, backAtmIv);
  const ivBase = Math.max(0.04, Math.min(2.5, ivJ * atmRatio));
  const spotShift = beta !== 0 ? beta * Math.log(Math.max(Seval, 1e-9) / Math.max(S0, 1e-9)) : 0.0;
  return Math.max(0.04, Math.min(2.5, ivBase + spotShift + globalIvOffset + legIvOffset));
}

export function projectForward(
  F0Leg: number,
  Seval: number,
  S0: number,
  carryRate: number,
  daysForward: number,
  legDte: number
): number {
  if (daysForward >= legDte - 1e-9) return Seval;
  if (daysForward <= 1e-9) return F0Leg * (Seval / S0);
  const dtYr = daysForward / 365.0;
  const F0Dt = S0 * Math.exp(carryRate * dtYr);
  return F0Leg * (Seval / F0Dt);
}

export function legRoundTripCost(leg: Leg): number {
  const qtyAbs = Math.abs(leg.qty);
  const spread = Math.max(leg.ask - leg.bid, 0);
  return (SLIPPAGE_BID_ASK_FRAC * spread * CONTRACT_MULT + ROUND_TRIP_FEE_PER_CONTRACT) * qtyAbs;
}

export function checkDefinedRisk(legs: Leg[]): boolean {
  const active = legs.filter((l) => l.enabled && l.qty !== 0);
  if (active.length === 0) return false;
  const exps = Array.from(new Set(active.map((l) => l.dte))).sort((a, b) => a - b);
  for (const e of exps) {
    let remC = 0;
    let remP = 0;
    for (const l of active) {
      if (l.dte >= e - 1e-9) {
        if (l.option_type === 'C') remC += l.qty;
        else remP += l.qty;
      }
    }
    if (remC < 0 || remP < 0) return false;
  }
  return true;
}

export function getFrontSliceInfo(legs: Leg[], fallbackDte = 7, fallbackIv = 0.16): { frontDte: number; frontAtmIv: number } {
  const active = legs.filter((l) => l.enabled && l.qty !== 0);
  if (active.length === 0) return { frontDte: fallbackDte, frontAtmIv: fallbackIv };
  let best = active[0];
  for (const l of active) {
    if (l.dte < best.dte) best = l;
  }
  return { frontDte: best.dte, frontAtmIv: best.exp_atm_iv };
}

export function evaluatePoint(legs: Leg[], Seval: number, params: EvalParams): EvalPoint {
  const { S0, r, carryRate, frontDte, frontAtmIv, daysForward, beta, globalIvOffset, optionstratMode, capital } = params;
  let totalVal = 0;
  let entryVal = 0;
  let totalCost = 0;
  let delta = 0;
  let gamma = 0;
  let theta = 0;
  let vega = 0;
  let weightedVega = 0;
  let volga = 0;

  for (const leg of legs) {
    if (!leg.enabled || leg.qty === 0) continue;
    const remDte = Math.max(leg.dte - daysForward, 0);
    const Trem = remDte / 365.0;
    const F = projectForward(leg.forward, Seval, S0, carryRate, daysForward, leg.dte);
    const iv = projectLegIv(
      leg.iv,
      leg.dte,
      frontDte,
      daysForward,
      frontAtmIv,
      leg.exp_atm_iv,
      Seval,
      S0,
      beta,
      globalIvOffset,
      leg.iv_offset || 0,
      optionstratMode
    );
    const g = black76Greeks(F, Seval, leg.strike, Trem, remDte, r, iv, leg.option_type);
    const multQty = leg.qty * CONTRACT_MULT;
    totalVal += multQty * g.price;
    const entryPx = optionstratMode ? leg.entry_price : leg.entry_price;
    entryVal += multQty * entryPx;
    if (!optionstratMode) {
      totalCost += legRoundTripCost(leg);
    }
    delta += multQty * g.delta;
    gamma += multQty * g.gamma;
    theta += multQty * g.thetaDay;
    vega += multQty * g.vega;
    weightedVega += multQty * g.weightedVega;
    volga += multQty * g.volga;
  }

  const pnl = totalVal - entryVal - totalCost;
  const pnlPct = capital > 0 ? (100.0 * pnl) / capital : 0;
  return { spot: Seval, pnl, pnlPct, delta, gamma, theta, vega, weightedVega, volga };
}

export function evaluatePnlOnly(
  legs: Leg[],
  Seval: number,
  S0: number,
  r: number,
  carryRate: number,
  frontDte: number,
  frontAtmIv: number,
  daysForward: number,
  beta: number,
  globalIvOffset: number,
  optionstratMode: boolean
): number {
  let totalVal = 0;
  let entryVal = 0;
  let totalCost = 0;
  for (const leg of legs) {
    if (!leg.enabled || leg.qty === 0) continue;
    const remDte = Math.max(leg.dte - daysForward, 0);
    const Trem = remDte / 365.0;
    const F = projectForward(leg.forward, Seval, S0, carryRate, daysForward, leg.dte);
    const iv = projectLegIv(
      leg.iv,
      leg.dte,
      frontDte,
      daysForward,
      frontAtmIv,
      leg.exp_atm_iv,
      Seval,
      S0,
      beta,
      globalIvOffset,
      leg.iv_offset || 0,
      optionstratMode
    );
    const px = black76Price(F, leg.strike, Trem, r, iv, leg.option_type);
    totalVal += leg.qty * CONTRACT_MULT * px;
    entryVal += leg.qty * CONTRACT_MULT * leg.entry_price;
    if (!optionstratMode) {
      totalCost += legRoundTripCost(leg);
    }
  }
  return totalVal - entryVal - totalCost;
}

function buildSkewedStudentTWeights(
  Sgrid: number[],
  F0Dt: number,
  sigmaRealized: number,
  dtYears: number,
  df = 5.0,
  skew = 0.1
): number[] {
  const n = Sgrid.length;
  const sigH = Math.max(sigmaRealized * Math.sqrt(Math.max(dtYears, 1e-9)), 1e-5);
  const x = Sgrid.map((s) => Math.log(Math.max(s, 1e-9) / F0Dt));
  const baseScale = sigH / Math.sqrt(df / (df - 2.0));
  const scaleL = baseScale * (1.0 + skew);
  const scaleR = baseScale * (1.0 - skew);

  const dxStep = new Array<number>(n);
  dxStep[0] = 0.5 * (x[1] - x[0]);
  dxStep[n - 1] = 0.5 * (x[n - 1] - x[n - 2]);
  for (let i = 1; i < n - 1; i++) {
    dxStep[i] = 0.5 * (x[i + 1] - x[i - 1]);
  }

  const calcW = (mu: number): number[] => {
    const w = new Array<number>(n);
    let sum = 0;
    for (let i = 0; i < n; i++) {
      const dx = x[i] - mu;
      const s = dx < 0 ? scaleL : scaleR;
      const u = dx / s;
      const dens = Math.pow(1.0 + (u * u) / df, -0.5 * (df + 1.0));
      const wi = dens * dxStep[i];
      w[i] = wi;
      sum += wi;
    }
    if (sum <= 0) return w.fill(1 / n);
    for (let i = 0; i < n; i++) w[i] /= sum;
    return w;
  };

  // Bisection to enforce E[S] == F0Dt
  let lo = -3.0 * sigH;
  let hi = 3.0 * sigH;
  const meanDiff = (mu: number): number => {
    const w = calcW(mu);
    let m = 0;
    for (let i = 0; i < n; i++) m += w[i] * Sgrid[i];
    return m - F0Dt;
  };
  let fLo = meanDiff(lo);
  let mu = -0.5 * sigH * sigH;
  if (fLo * meanDiff(hi) <= 0) {
    for (let iter = 0; iter < 40; iter++) {
      const mid = 0.5 * (lo + hi);
      const fMid = meanDiff(mid);
      if (Math.abs(fMid) < 1e-6 * F0Dt) {
        mu = mid;
        break;
      }
      if (fLo * fMid <= 0) {
        hi = mid;
      } else {
        lo = mid;
        fLo = fMid;
      }
      mu = mid;
    }
  }
  return calcW(mu);
}

function findCrossing(Sgrid: number[], vals: number[], idxStart: number, step: number, threshold: number): number | null {
  const n = Sgrid.length;
  let i = idxStart;
  while (i + step >= 0 && i + step < n) {
    const v0 = vals[i];
    const v1 = vals[i + step];
    if (v1 <= threshold) {
      if (Math.abs(v0 - v1) < 1e-12) return Sgrid[i + step];
      const frac = (v0 - threshold) / (v0 - v1);
      return Sgrid[i] + frac * (Sgrid[i + step] - Sgrid[i]);
    }
    i += step;
  }
  return null;
}

export function recomputeLiveMetrics(
  legs: Leg[],
  chain: ChainSnapshot,
  holdDays: number,
  rvIvRatio: number,
  beta: number,
  globalIvOffset = 0.0
): StructureMetrics {
  const active = legs.filter((l) => l.enabled && l.qty !== 0);
  const S0 = chain.effective_spot;
  const r = chain.risk_free_rate;
  const carryRate = chain.carry_rate;
  const definedRisk = checkDefinedRisk(active);
  const { frontDte, frontAtmIv } = getFrontSliceInfo(active, 7, 0.16);
  const effHold = Math.min(Math.max(holdDays, 0.25), frontDte);
  const dtYr = effHold / 365.0;
  const sigmaImpH = Math.max(frontAtmIv * Math.sqrt(dtYr), 1e-5);
  const sigmaReal = Math.max(frontAtmIv * rvIvRatio, 0.02);
  const F0Dt = S0 * Math.exp(carryRate * dtYr);

  // Conservative capital
  let entryVal = 0;
  let totalCost = 0;
  for (const l of active) {
    entryVal += l.qty * CONTRACT_MULT * l.entry_price;
    totalCost += legRoundTripCost(l);
  }
  const netDebit = Math.max(entryVal + totalCost, 0);
  const strikes = Array.from(new Set(active.map((l) => l.strike))).sort((a, b) => a - b);
  const testPts = [0.01, S0 * 0.4, S0 * 0.7, ...strikes, S0, S0 * 1.3, S0 * 1.7, S0 * 2.5];
  let minIntr = Infinity;
  for (const s of testPts) {
    let payoff = 0;
    for (const l of active) {
      const intr = l.option_type === 'C' ? Math.max(s - l.strike, 0) : Math.max(l.strike - s, 0);
      payoff += l.qty * CONTRACT_MULT * intr;
    }
    if (payoff < minIntr) minIntr = payoff;
  }
  const intrinsicMaxLoss = active.length > 0 ? Math.max(entryVal + totalCost - minIntr, 0) : 100;

  let worstStress = 0;
  for (let j = 0; j < 45; j++) {
    const s = S0 * (0.55 + (0.9 * j) / 44);
    for (const ivSh of [-0.05, 0, 0.08]) {
      const p = evaluatePnlOnly(active, s, S0, r, carryRate, frontDte, frontAtmIv, frontDte, beta, ivSh, false);
      if (p < worstStress) worstStress = p;
    }
  }
  const capital = Math.max(netDebit, intrinsicMaxLoss, Math.max(-worstStress, 0), 100);

  // Canonical ±4σ grid (161 pts, idx 80 = S0)
  const N = 161;
  const idxSpot = 80;
  const Sgrid = new Array<number>(N);
  const pnlGrid = new Array<number>(N);
  for (let i = 0; i < N; i++) {
    const z = -4.0 + (8.0 * i) / (N - 1);
    const s = S0 * Math.exp(z * sigmaImpH);
    Sgrid[i] = s;
    pnlGrid[i] = evaluatePnlOnly(active, s, S0, r, carryRate, frontDte, frontAtmIv, effHold, beta, globalIvOffset, false);
  }
  const weights = buildSkewedStudentTWeights(Sgrid, F0Dt, sigmaReal, dtYr, 5.0, 0.1);
  let vrpEv = 0;
  let winProb = 0;
  for (let i = 0; i < N; i++) {
    vrpEv += weights[i] * pnlGrid[i];
    if (pnlGrid[i] > 0) winProb += weights[i];
  }
  winProb *= 100.0;
  const rocPct = (100.0 * vrpEv) / capital;

  const atmPnl0 = pnlGrid[idxSpot];
  const atmPnlM3 = evaluatePnlOnly(active, S0, S0, r, carryRate, frontDte, frontAtmIv, effHold, beta, globalIvOffset - 0.03, false);
  const atmPnlP3 = evaluatePnlOnly(active, S0, S0, r, carryRate, frontDte, frontAtmIv, effHold, beta, globalIvOffset + 0.03, false);

  let downOpen = false;
  let upOpen = false;
  let beDown: number | null = null;
  let beUp: number | null = null;
  let downBufSd = 0;
  let upBufSd = 0;
  let downBufPct = 0;
  let upBufPct = 0;

  if (atmPnl0 > 0) {
    beDown = findCrossing(Sgrid, pnlGrid, idxSpot, -1, 0);
    beUp = findCrossing(Sgrid, pnlGrid, idxSpot, 1, 0);
    if (beDown === null) {
      downOpen = true;
      downBufSd = 4.0;
      downBufPct = 100.0 * (1.0 - Math.exp(-4.0 * sigmaImpH));
    } else {
      downBufSd = Math.abs(Math.log(beDown / S0)) / sigmaImpH;
      downBufPct = (100.0 * (S0 - beDown)) / S0;
    }
    if (beUp === null) {
      upOpen = true;
      upBufSd = 4.0;
      upBufPct = 100.0 * (Math.exp(4.0 * sigmaImpH) - 1.0);
    } else {
      upBufSd = Math.abs(Math.log(beUp / S0)) / sigmaImpH;
      upBufPct = (100.0 * (beUp - S0)) / S0;
    }
  }
  const symBufSd = Math.min(downBufSd, upBufSd);

  const exitThresh = -0.05 * capital;
  const lowerExit = atmPnl0 > exitThresh ? findCrossing(Sgrid, pnlGrid, idxSpot, -1, exitThresh) : S0;
  const upperExit = atmPnl0 > exitThresh ? findCrossing(Sgrid, pnlGrid, idxSpot, 1, exitThresh) : S0;

  // Net T+0 Greeks
  const t0Eval = evaluatePoint(active, S0, {
    S0,
    r,
    carryRate,
    frontDte,
    frontAtmIv,
    daysForward: 0,
    beta: 0,
    globalIvOffset,
    optionstratMode: false,
    capital,
  });

  let maxRelSpread = 0;
  let exDivTrap = false;
  for (const l of active) {
    const sp = Math.max(l.ask - l.bid, 0);
    const rel = sp / Math.max(l.mid, 0.5);
    if (rel > maxRelSpread) maxRelSpread = rel;
    if (l.qty < 0 && l.option_type === 'C' && chain.discrete_dividends?.length) {
      const intr = Math.max(S0 - l.strike, 0);
      const extr = Math.max(l.mid - intr, 0);
      for (const div of chain.discrete_dividends) {
        if (l.dte >= div.before_dte && extr < div.amount) exDivTrap = true;
      }
    }
  }

  const checks: StructureChecks = {
    defined_risk: definedRisk,
    positive_ev: vrpEv > 0,
    centered_buffer: atmPnl0 > 0 && symBufSd >= 0.8,
    dual_iv_survival: atmPnlM3 > 0 && atmPnlP3 > 0,
    liquidity: !exDivTrap && maxRelSpread <= 0.35 && totalCost <= Math.max(0.12 * capital, 600),
  };
  const passed = Object.values(checks).filter(Boolean).length;
  const badge: 'PASS' | 'WARN' | 'FAIL' = passed === 5 ? 'PASS' : definedRisk && passed >= 3 ? 'WARN' : 'FAIL';

  return {
    badge,
    checks,
    capital: Number(capital.toFixed(2)),
    net_debit: Number(entryVal.toFixed(2)),
    total_cost: Number(totalCost.toFixed(2)),
    vrp_ev: Number(vrpEv.toFixed(2)),
    roc_pct: Number(rocPct.toFixed(2)),
    win_prob: Number(winProb.toFixed(1)),
    atm_pnl_iv_m3: Number(atmPnlM3.toFixed(2)),
    atm_pnl_iv_0: Number(atmPnl0.toFixed(2)),
    atm_pnl_iv_p3: Number(atmPnlP3.toFixed(2)),
    downside_buf_sd: Number(downBufSd.toFixed(2)),
    upside_buf_sd: Number(upBufSd.toFixed(2)),
    sym_buf_sd: Number(symBufSd.toFixed(2)),
    downside_buf_pct: Number(downBufPct.toFixed(2)),
    upside_buf_pct: Number(upBufPct.toFixed(2)),
    downside_open: downOpen,
    upside_open: upOpen,
    be_down: beDown !== null ? Number(beDown.toFixed(2)) : null,
    be_up: beUp !== null ? Number(beUp.toFixed(2)) : null,
    lower_exit_trigger: lowerExit !== null ? Number(lowerExit.toFixed(2)) : null,
    upper_exit_trigger: upperExit !== null ? Number(upperExit.toFixed(2)) : null,
    net_delta: Number(t0Eval.delta.toFixed(2)),
    net_gamma: Number(t0Eval.gamma.toFixed(4)),
    net_theta: Number(t0Eval.theta.toFixed(2)),
    net_vega: Number(t0Eval.vega.toFixed(2)),
    net_weighted_vega: Number(t0Eval.weightedVega.toFixed(2)),
    net_volga: Number(t0Eval.volga.toFixed(2)),
    front_dte: Number(frontDte.toFixed(4)),
    front_atm_iv: Number(frontAtmIv.toFixed(6)),
    hold_days: Number(effHold.toFixed(2)),
    sigma_move_imp: Number(sigmaImpH.toFixed(6)),
  };
}
