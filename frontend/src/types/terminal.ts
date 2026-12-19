import type { OptionType, SessionInfo } from '../math/black76';

export interface HealthResponse {
  status: string;
  has_env_tt_creds: boolean;
  core_engine: 'rust' | 'numpy';
  highs_version: string;
}

export interface VolStats {
  iv_atm_front: number;
  iv: {
    d14: number | null;
    d30: number | null;
    d45: number | null;
  };
  hv: {
    '10': number | null;
    '20': number | null;
    '30': number | null;
  };
  rv_iv: {
    '10': number | null;
    '20': number | null;
    '30': number | null;
  };
  headline_rv_iv: number | null;
  rv_source: 'dxlink' | 'cache' | 'yahoo' | 'unavailable' | string;
  rv_reason: string | null;
  as_of: string;
}

export interface FeedAudit {
  raw_contracts?: number;
  eligible_contracts?: number;
  coverage_pct: number;
  expected_contracts?: number;
  received_contracts?: number;
  missing_contracts?: number;
  coverage_by_expiration?: Record<string, number>;
  coverage_by_type?: Record<string, number>;
  strike_range_by_expiration?: Record<string, [number, number]>;
  dropped_liquidity: number | Record<string, number>;
  dropped_delta?: number;
  convexity_removed: number;
  spot_anchored?: boolean;
  raw_spot?: number;
  effective_spot?: number;
  discrete_divs_detected?: Array<{ expiry: string; amount: number }>;
}

export interface ChainContract {
  symbol: string;
  expiration: string;
  option_type: OptionType;
  strike: number;
  bid: number;
  ask: number;
  mid: number;
  iv: number;
  iv_cal_eq?: number;
  delta: number;
  gamma?: number;
  theta?: number;
  vega?: number;
  open_interest?: number;
  skew_slope?: number;
}

export interface ChainExpiration {
  expiration: string;
  dte_trading: number;
  dte_cal: number;
  t_tr: number;
  t_cal: number;
  forward: number;
  carry: number;
  atm_iv: number;
  skew_slope: number;
  contracts: ChainContract[];
}

export interface SnapshotSummary {
  snapshot_id: string;
  symbol: string;
  source: string;
  as_of: string;
  spot: number;
  raw_spot: number;
  spot_anchored: boolean;
  rate: number;
  rate_source: string;
  n_expirations: number;
  n_contracts: number;
  expirations: string[];
  clock: {
    timezone?: string;
    as_of_et?: string;
    market_open: boolean;
    sessions: SessionInfo[];
  };
  vol_stats: VolStats;
  feed_audit: FeedAudit;
}

export interface FullChainSnapshot extends Omit<SnapshotSummary, 'expirations' | 'n_expirations' | 'n_contracts'> {
  market_open?: boolean;
  discrete_dividends?: Array<{ expiry: string; amount: number }>;
  expirations: ChainExpiration[];
}

export interface SolverRules {
  qty_ub: number;
  min_legs: number;
  max_legs: number;
  plateau_sd: number;
  plateau_target_sd: number;
  plateau_eps_bpr: number;
  core_eps_bpr: number;
  bpr_min: number;
  bpr_ub: number;
  bpr_model: 'conservative' | 'regt_intrinsic';
  phi_entry: number;
  phi_exit: number;
  fee_per_side: number;
  rv_iv_ratio: number;
  velocity_on: boolean;
  rho_min: number;
  theta_min: number;
  short_front_theta: boolean;
  lambda_tail_2p2: number;
  lambda_tail_2p5: number;
  kappa_slope: number;
  obj_lambda_bpr: number;
  obj_lambda_tail: number;
  obj_lambda_theta: number;
  obj_omega_tiebreak: number;
  primitive_only: boolean;
  allow_relaxation: boolean;
  node_limit: number;
  mip_rel_gap: number;
  mip_abs_gap: number;
  min_score: number;
  seed: number;
  include_triples: boolean;
  triples_anchor_mode: 'smart_weekly_monthly' | 'all_expirations';
}

export const DEFAULT_SOLVER_RULES: SolverRules = {
  qty_ub: 3,
  min_legs: 2,
  max_legs: 12,
  plateau_sd: 1.3,
  plateau_target_sd: 2.0,
  plateau_eps_bpr: 0.005,
  core_eps_bpr: 0.0,
  bpr_min: 250.0,
  bpr_ub: 60000.0,
  bpr_model: 'conservative',
  phi_entry: 0.25,
  phi_exit: 0.25,
  fee_per_side: 1.5,
  rv_iv_ratio: 0.85,
  velocity_on: false,
  rho_min: 0.12,
  theta_min: 0.002,
  short_front_theta: false,
  lambda_tail_2p2: 1.0,
  lambda_tail_2p5: 1.5,
  kappa_slope: 1.0,
  obj_lambda_bpr: 0.12,
  obj_lambda_tail: 0.25,
  obj_lambda_theta: 0.5,
  obj_omega_tiebreak: 15.0,
  primitive_only: true,
  allow_relaxation: true,
  node_limit: 2000,
  mip_rel_gap: 0.0001,
  mip_abs_gap: 1e-6,
  min_score: 0.0,
  seed: 0,
  include_triples: true,
  triples_anchor_mode: 'smart_weekly_monthly',
};

export interface StructureLeg {
  symbol: string;
  expiration: string;
  option_type: OptionType;
  strike: number;
  qty: number;
  mid: number;
  bid: number;
  ask: number;
  iv: number;
  iv_cal_eq: number;
  dte_trading: number;
  dte_cal: number;
}

export interface StructureRelaxation {
  constraint: string;
  from: unknown;
  to: unknown;
}

export interface StructurePayload {
  id: string;
  window: string[];
  wave: 1 | 2;
  best_hold_days: number;
  feasible_holds: number[];
  legs: StructureLeg[];
  metrics: {
    bpr: number;
    net_debit: number;
    slippage_drag_usd: number;
    slippage_drag_pct: number;
    p_atm: number;
    ret_on_bpr_pct: number;
    theta_per_day: number;
    theta_over_bpr_pct: number;
    plateau_sd: {
      down: number;
      up: number;
    };
    tail_2p5_down: number;
    tail_2p5_up: number;
    j: number;
    ev_usd?: number;
    ev_roc_pct?: number;
    win_prob_pct?: number;
    atm_pnl_vol_down?: number;
    atm_pnl_vol_up?: number;
    min_core_vol_pnl?: number;
    greeks: {
      delta: number;
      gamma: number;
      theta: number;
      vega: number;
      weighted_vega: number;
      volga: number;
      vanna: number;
    };
  };
  proof: 'optimal' | 'gap' | 'node_limit';
  relaxations: StructureRelaxation[];
  payoff_group_id: string;
  sizing: {
    n_for_budget: number | null;
  };
}

export interface DiscoveryPlan {
  wave1_windows: number;
  wave2_windows: number;
  holds: number;
  lp_feasible: number;
  lp_infeasible: number;
}

export interface DiscoveryProgress {
  wave: 1 | 2;
  windows_done: number;
  windows_total: number;
  current: {
    window: string[];
    hold_days: number;
  };
  solves: number;
  nodes: number;
  structures_found: number;
  node_limit_windows: number;
  elapsed_s: number;
  eta_s: number | null;
  state: 'running' | 'paused';
}

export interface RelaxationEvent {
  level: string;
  relaxed: StructureRelaxation[];
  reason: string;
}

export interface EditableLeg {
  uid: string;
  symbol: string;
  expiration: string;
  option_type: OptionType;
  strike: number;
  qty: number;
  bid: number;
  ask: number;
  mid: number;
  iv: number;
  entry_price: number;
  iv_offset: number;
  enabled: boolean;
}

export type PayoffMetricKey =
  | 'pnl_usd'
  | 'pnl_pct'
  | 'delta'
  | 'gamma'
  | 'theta'
  | 'vega'
  | 'volga'
  | 'vanna';

export interface McRunRequest {
  snapshot_id: string;
  legs: Array<{
    symbol: string;
    expiration: string;
    option_type: OptionType;
    strike: number;
    qty: number;
    entry_price: number | null;
    iv_override: number | null;
  }>;
  hold_days: number | null;
  target_roc_pct: number;
  target_basis: 'bpr' | 'peak';
  stop_loss_pct: number;
  paths: number;
  seed: number;
  rv_iv_override: number | null;
  rho_down: number;
  rho_up: number;
  vol_of_vol: number;
  stickiness: number;
}

export interface McResult {
  bpr: number;
  hold_days: number;
  target_roc_pct: number;
  target_basis: 'bpr' | 'peak';
  target_usd: number;
  rv_iv_used: number;
  metrics: {
    hit_pct: number;
    win_pct: number;
    avg_days_to_exit: number;
    avg_days_given_hit: number | null;
    mc_ev: number;
    mc_roc_pct: number;
    es5: number;
    win_down: number | null;
    win_mid: number | null;
    win_up: number | null;
    hit_down: number | null;
    hit_mid: number | null;
    hit_up: number | null;
    win_vol_up: number | null;
    win_vol_down: number | null;
    bucket_counts: {
      down: number;
      mid: number;
      up: number;
    };
  };
  path_fan: {
    days: number[];
    p5: number[];
    p25: number[];
    p50: number[];
    p75: number[];
    p95: number[];
    sample_paths: number[][];
  };
  histogram: {
    bin_edges_pct: number[];
    counts: number[];
    hit_mass_pct: number;
  };
  stress_heatmap: {
    z_grid: number[];
    iv_shift_grid: number[];
    roc_matrix: number[][];
    breakeven_contour: [number, number][];
  };
  buffer_expansion: Array<{
    shock_sigma: number;
    spot_shocked: number;
    be_down_sd: number;
    be_up_sd: number;
    expansion_down: number;
    expansion_up: number;
  }>;
  convergence: {
    n_paths: number;
    hit_se_pct: number;
    seed: number;
    elapsed_ms: number;
    engine: 'rust' | 'numpy';
  };
}

export interface McEvolveCandidate {
  legs: Array<{
    symbol: string;
    expiration: string;
    option_type: OptionType;
    strike: number;
    qty: number;
  }>;
  mutation_summary: string;
  bpr: number;
  hit_pct: number;
  win_down: number;
  win_up: number;
  mc_ev: number;
  mc_roc_pct: number;
  score: number;
}

export interface McEvolveResult {
  baseline: Omit<McEvolveCandidate, 'mutation_summary'>;
  candidates: McEvolveCandidate[];
  elapsed_ms: number;
  engine: 'rust' | 'numpy';
}
