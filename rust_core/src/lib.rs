// =============================================================================
// SPX Architect v5 — Complete Native Rust Math Core (`rust_core/src/lib.rs`)
// Build: `maturin develop --release --manifest-path rust_core/Cargo.toml`
// =============================================================================

use pyo3::prelude::*;
use rand::rngs::StdRng;
use rand::SeedableRng;
use rand_distr::{Distribution, Poisson, StandardNormal, StudentT};
use rayon::prelude::*;
use std::f64::consts::FRAC_1_SQRT_2;

const INV_SQRT_2PI: f64 = 0.39894228040143267793994605993438;
const TRADING_DAYS_PER_YEAR: f64 = 252.0;
const CALENDAR_DAYS_PER_YEAR: f64 = 365.0;

#[inline(always)]
fn norm_pdf(x: f64) -> f64 {
    INV_SQRT_2PI * (-0.5 * x * x).exp()
}

#[inline(always)]
fn norm_cdf(x: f64) -> f64 {
    0.5 * libm::erfc(-x * FRAC_1_SQRT_2)
}

#[inline(always)]
fn black76_price_scalar(f: f64, k: f64, t_tr: f64, t_cal: f64, r: f64, sigma: f64, is_call: bool) -> f64 {
    let df = (-r * t_cal.max(0.0)).exp();
    if t_tr <= 1e-9 || sigma <= 1e-9 {
        let intr = if is_call { (f - k).max(0.0) } else { (k - f).max(0.0) };
        return df * intr;
    }
    let sqrt_t = t_tr.sqrt();
    let vol_sqrt_t = sigma * sqrt_t;
    let d1 = ((f / k).ln() + 0.5 * sigma * sigma * t_tr) / vol_sqrt_t;
    let d2 = d1 - vol_sqrt_t;
    if is_call {
        df * (f * norm_cdf(d1) - k * norm_cdf(d2))
    } else {
        df * (k * norm_cdf(-d2) - f * norm_cdf(-d1))
    }
}

#[inline(always)]
fn black76_full_scalar(
    f: f64,
    k: f64,
    t_tr: f64,
    t_cal: f64,
    r: f64,
    sigma: f64,
    s: f64,
    is_call: bool,
) -> (f64, f64, f64, f64, f64, f64, f64, f64) {
    let df = (-r * t_cal.max(0.0)).exp();
    if t_tr <= 1e-9 || sigma <= 1e-9 {
        let price = black76_price_scalar(f, k, t_tr, t_cal, r, sigma, is_call);
        let delta = if is_call {
            if f > k { df } else if f < k { 0.0 } else { 0.5 * df }
        } else {
            if f < k { -df } else if f > k { 0.0 } else { -0.5 * df }
        };
        return (price, delta, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    }
    let sqrt_t = t_tr.sqrt();
    let vol_sqrt_t = sigma * sqrt_t;
    let d1 = ((f / k).ln() + 0.5 * sigma * sigma * t_tr) / vol_sqrt_t;
    let d2 = d1 - vol_sqrt_t;
    let pdf_d1 = norm_pdf(d1);

    let (price, delta_f) = if is_call {
        let nd1 = norm_cdf(d1);
        let nd2 = norm_cdf(d2);
        (df * (f * nd1 - k * nd2), df * nd1)
    } else {
        let nmd1 = norm_cdf(-d1);
        let nmd2 = norm_cdf(-d2);
        (df * (k * nmd2 - f * nmd1), -df * nmd1)
    };

    let gamma = (df * pdf_d1) / (f * vol_sqrt_t);
    let vega = 0.01 * df * f * pdf_d1 * sqrt_t;
    let w_vega = vega * ((30.0 / TRADING_DAYS_PER_YEAR) / t_tr.max(1.0 / TRADING_DAYS_PER_YEAR)).sqrt();
    let theta_per_td = -(df * f * pdf_d1 * sigma) / (2.0 * TRADING_DAYS_PER_YEAR * sqrt_t)
        + (r * price) / CALENDAR_DAYS_PER_YEAR;
    let volga = 0.0001 * df * f * pdf_d1 * sqrt_t * (d1 * d2 / sigma);
    let vanna = -0.01 * df * pdf_d1 * (d2 / sigma) * (f / s);

    (price, delta_f, gamma, theta_per_td, vega, w_vega, volga, vanna)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn black76_batch_rs(
    f: Vec<f64>,
    k: Vec<f64>,
    t_tr: Vec<f64>,
    t_cal: Vec<f64>,
    r: f64,
    sigma: Vec<f64>,
    s: Vec<f64>,
    is_call: Vec<bool>,
) -> PyResult<(
    Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>,
    Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>,
)> {
    let n = f.len();
    let results: Vec<_> = (0..n)
        .into_par_iter()
        .map(|i| black76_full_scalar(f[i], k[i], t_tr[i], t_cal[i], r, sigma[i], s[i], is_call[i]))
        .collect();

    let (mut price, mut delta, mut gamma, mut theta) = (
        Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n)
    );
    let (mut vega, mut w_vega, mut volga, mut vanna) = (
        Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n)
    );
    for row in results {
        price.push(row.0); delta.push(row.1); gamma.push(row.2); theta.push(row.3);
        vega.push(row.4); w_vega.push(row.5); volga.push(row.6); vanna.push(row.7);
    }
    Ok((price, delta, gamma, theta, vega, w_vega, volga, vanna))
}

#[pyfunction]
fn implied_vol_batch_rs(
    mid: Vec<f64>,
    f: Vec<f64>,
    k: Vec<f64>,
    t_tr: Vec<f64>,
    t_cal: Vec<f64>,
    r: f64,
    is_call: Vec<bool>,
) -> PyResult<Vec<f64>> {
    let n = mid.len();
    let out: Vec<f64> = (0..n)
        .into_par_iter()
        .map(|i| {
            let (m, fi, ki, tt, tc, call) = (mid[i], f[i], k[i], t_tr[i], t_cal[i], is_call[i]);
            if !m.is_finite() || tt <= 1e-9 { return f64::NAN; }
            let df = (-r * tc.max(0.0)).exp();
            let intr = df * if call { (fi - ki).max(0.0) } else { (ki - fi).max(0.0) };
            let upper = df * if call { fi } else { ki };
            if m <= intr + 1e-9 || m >= upper - 1e-9 { return f64::NAN; }

            let mut lo = 1e-4_f64;
            let mut hi = 5.0_f64;
            let mut sig = (m / (df * fi * 0.4 * tt.sqrt())).clamp(0.05, 1.5);
            for _ in 0..100 {
                let p = black76_price_scalar(fi, ki, tt, tc, r, sig, call);
                let diff = p - m;
                if diff > 0.0 { hi = sig; } else { lo = sig; }
                let sqrt_t = tt.sqrt();
                let d1 = ((fi / ki).ln() + 0.5 * sig * sig * tt) / (sig * sqrt_t);
                let vega_raw = df * fi * norm_pdf(d1) * sqrt_t;
                if vega_raw > 1e-12 && (diff / vega_raw).abs() < 1e-12 { return sig; }
                let cand = if vega_raw > 1e-12 { sig - diff / vega_raw } else { 0.5 * (lo + hi) };
                sig = if cand > lo && cand < hi { cand } else { 0.5 * (lo + hi) };
                if (hi - lo) < 1e-12 { return sig; }
            }
            sig
        })
        .collect();
    Ok(out)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn build_scenario_matrices_rs(
    f0: Vec<f64>,
    k: Vec<f64>,
    t_tr: Vec<f64>,
    t_cal: Vec<f64>,
    r: f64,
    iv0: Vec<f64>,
    carry: Vec<f64>,
    skew_slope: Vec<f64>,
    exec_buy: Vec<f64>,
    exec_sell: Vec<f64>,
    half_spread: Vec<f64>,
    is_call: Vec<bool>,
    s0: f64,
    sigma_h: f64,
    tau_h_tr: f64,
    tau_h_cal: f64,
    z_grid: Vec<f64>,
    beta_s: f64,
    eta: f64,
    delta_v: f64,
    phi_exit: f64,
    fee_per_side: f64,
) -> PyResult<(Vec<f64>, Vec<f64>)> {
    let nc = f0.len();
    let nz = z_grid.len();
    let stride_c = nz * 5;
    let mut pi_plus = vec![0.0_f64; nc * stride_c];
    let mut pi_minus = vec![0.0_f64; nc * stride_c];

    let rows: Vec<(Vec<f64>, Vec<f64>)> = (0..nc)
        .into_par_iter()
        .map(|i| {
            let mut row_p = vec![0.0_f64; stride_c];
            let mut row_m = vec![0.0_f64; stride_c];
            let t_rem_tr = (t_tr[i] - tau_h_tr).max(0.0);
            let t_rem_cal = (t_cal[i] - tau_h_cal).max(0.0);
            let carry_disc = (carry[i] * tau_h_cal).exp();
            let buy_cost = 100.0 * exec_buy[i] + 100.0 * phi_exit * half_spread[i] + 2.0 * fee_per_side;
            let sell_net = 100.0 * exec_sell[i] - 100.0 * phi_exit * half_spread[i] - 2.0 * fee_per_side;

            for (zi, &z) in z_grid.iter().enumerate() {
                let l = (z * sigma_h) / s0;
                let spot_z = s0 * l.exp();
                let fwd_z = f0[i] * spot_z / (s0 * carry_disc);
                let base_iv = iv0[i] - eta * skew_slope[i] * l;
                let ivs = [
                    base_iv.clamp(0.04, 2.50),
                    (base_iv + beta_s * l).clamp(0.04, 2.50),
                    (base_iv - 0.5 * beta_s * l).clamp(0.04, 2.50),
                    (base_iv + delta_v).clamp(0.04, 2.50),
                    (base_iv - delta_v).clamp(0.04, 2.50),
                ];
                for u in 0..5 {
                    let val = 100.0 * black76_price_scalar(fwd_z, k[i], t_rem_tr, t_rem_cal, r, ivs[u], is_call[i]);
                    let idx = zi * 5 + u;
                    row_p[idx] = val - buy_cost;
                    row_m[idx] = sell_net - val;
                }
            }
            (row_p, row_m)
        })
        .collect();

    for (i, (rp, rm)) in rows.into_iter().enumerate() {
        let start = i * stride_c;
        pi_plus[start..start + stride_c].copy_from_slice(&rp);
        pi_minus[start..start + stride_c].copy_from_slice(&rm);
    }
    Ok((pi_plus, pi_minus))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn eval_bpr_stress_max_rs(
    q_plus: Vec<f64>,
    q_minus: Vec<f64>,
    debit: f64,
    intr_mat_flat: Vec<f64>,
    stress_p_flat: Vec<f64>,
    stress_m_flat: Vec<f64>,
    n_contracts: usize,
    n_intr: usize,
    n_stress: usize,
    bpr_min: f64,
    include_stress: bool,
) -> PyResult<(f64, i32, usize)> {
    let mut best = bpr_min;
    let mut kind = 0_i32;
    let mut best_idx = 0_usize;
    if debit > best { best = debit; kind = 1; }

    let active: Vec<(usize, f64, f64, f64)> = (0..n_contracts)
        .filter_map(|i| {
            let (qp, qm) = (q_plus[i], q_minus[i]);
            if qp != 0.0 || qm != 0.0 { Some((i, qp, qm, qp - qm)) } else { None }
        })
        .collect();

    for r in 0..n_intr {
        let base = r * n_contracts;
        let mut intr_sum = 0.0;
        for &(i, _, _, net_q) in &active { intr_sum += net_q * intr_mat_flat[base + i]; }
        let req = debit - 100.0 * intr_sum;
        if req > best { best = req; kind = 2; best_idx = r; }
    }

    if include_stress {
        for r in 0..n_stress {
            let base = r * n_contracts;
            let mut pnl = 0.0;
            for &(i, qp, qm, _) in &active {
                pnl += qp * stress_p_flat[base + i] + qm * stress_m_flat[base + i];
            }
            let req = -pnl;
            if req > best { best = req; kind = 3; best_idx = r; }
        }
    }
    Ok((best, kind, best_idx))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn verify_fine_grid_rs(
    f0: Vec<f64>,
    k: Vec<f64>,
    t_tr: Vec<f64>,
    t_cal: Vec<f64>,
    iv0: Vec<f64>,
    carry: Vec<f64>,
    skew_slope: Vec<f64>,
    exec_buy: Vec<f64>,
    exec_sell: Vec<f64>,
    half_spread: Vec<f64>,
    is_call: Vec<bool>,
    qty_signed: Vec<i32>,
    s0: f64,
    sigma_h: f64,
    tau_h_tr: f64,
    tau_h_cal: f64,
    r: f64,
    plateau_sd: f64,
    plateau_eps_bpr: f64,
    core_eps_bpr: f64,
    bpr: f64,
    beta_s: f64,
    eta: f64,
    delta_v: f64,
    phi_exit: f64,
    fee_per_side: f64,
    drop_anti_core: bool,
) -> PyResult<(bool, f64, f64)> {
    let n_legs = qty_signed.len();
    let req_hard = plateau_eps_bpr * bpr;
    let req_core = core_eps_bpr * bpr;
    let steps = ((2.0 * plateau_sd) / 0.02).round() as usize;

    let eval_pnl = |z: f64, beta_mult: f64, dv_shift: f64| -> f64 {
        let l = (z * sigma_h) / s0;
        let spot_z = s0 * l.exp();
        let mut total = 0.0;
        for i in 0..n_legs {
            let q = qty_signed[i];
            if q == 0 { continue; }
            let t_rem_tr = (t_tr[i] - tau_h_tr).max(0.0);
            let t_rem_cal = (t_cal[i] - tau_h_cal).max(0.0);
            let fwd_z = f0[i] * spot_z / (s0 * (carry[i] * tau_h_cal).exp());
            let iv = (iv0[i] - eta * skew_slope[i] * l + beta_mult * beta_s * l + dv_shift).clamp(0.04, 2.50);
            let val = 100.0 * black76_price_scalar(fwd_z, k[i], t_rem_tr, t_rem_cal, r, iv, is_call[i]);
            if q > 0 {
                let cost = 100.0 * exec_buy[i] + 100.0 * phi_exit * half_spread[i] + 2.0 * fee_per_side;
                total += (q as f64) * (val - cost);
            } else {
                let net = 100.0 * exec_sell[i] - 100.0 * phi_exit * half_spread[i] - 2.0 * fee_per_side;
                total += ((-q) as f64) * (net - val);
            }
        }
        total
    };

    let mut worst_viol = 0.0_f64;
    let mut worst_z = 0.0_f64;

    for si in 0..=steps {
        let z = -plateau_sd + (si as f64) * 0.02;
        for &bm in &[0.0_f64, 1.0_f64] {
            let pnl = eval_pnl(z, bm, 0.0);
            let viol = req_hard - pnl;
            if viol > worst_viol { worst_viol = viol; worst_z = z; }
        }
    }

    let core_z = [-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6];
    let beta_lo = if drop_anti_core { 0.0 } else { -0.5 };
    for &z in &core_z {
        for bi in 0..20 {
            let bm = beta_lo + (1.0 - beta_lo) * (bi as f64) / 19.0;
            for di in 0..20 {
                let dv = -delta_v + 2.0 * delta_v * (di as f64) / 19.0;
                if bm < 0.0 && dv.abs() > 0.5 * delta_v { continue; }
                let pnl = eval_pnl(z, bm, dv);
                let viol = req_core - pnl;
                if viol > worst_viol { worst_viol = viol; worst_z = z; }
            }
        }
    }

    Ok((worst_viol <= 1.0, worst_viol, worst_z))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn run_mc_paths_rs(
    f0: Vec<f64>,
    k: Vec<f64>,
    t_tr: Vec<f64>,
    t_cal: Vec<f64>,
    iv_entry: Vec<f64>,
    carry: Vec<f64>,
    skew_slope: Vec<f64>,
    exec_entry_usd: Vec<f64>,
    exit_slip_fee_usd: Vec<f64>,
    is_call: Vec<bool>,
    qty_signed: Vec<i32>,
    atm_ratios_flat: Vec<f64>,
    step_days: Vec<f64>,
    step_dt_tr: Vec<f64>,
    step_dt_cal: Vec<f64>,
    s0: f64,
    r: f64,
    iv_atm_e1: f64,
    rv_iv: f64,
    rho_down: f64,
    rho_up: f64,
    vol_of_vol: f64,
    stickiness: f64,
    bpr: f64,
    target_usd: f64,
    stop_loss_usd: f64,
    n_paths: usize,
    seed: u64,
    n_sample_paths: usize,
) -> PyResult<(
    Vec<f64>,
    Vec<f64>,
    Vec<bool>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<Vec<f64>>,
)> {
    let n_legs = qty_signed.len();
    let n_steps = step_days.len();
    let h_years = step_days.last().copied().unwrap_or(1.0) / TRADING_DAYS_PER_YEAR;
    let sigma_h = s0 * iv_atm_e1 * h_years.sqrt();

    let kappa_v = 4.0_f64;
    let y0 = iv_atm_e1.max(0.04).ln();
    let lambda_j = 2.5_f64;
    let mu_j = -0.025_f64;
    let sigma_j = 0.035_f64;
    let k_j = (mu_j + 0.5 * sigma_j * sigma_j).exp() - 1.0;
    let t_scale = (4.0_f64 / 6.0_f64).sqrt();

    let path_results: Vec<(f64, f64, bool, f64, f64, Vec<f64>)> = (0..n_paths)
        .into_par_iter()
        .map(|pid| {
            let pseed = seed ^ (pid as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let mut rng = StdRng::seed_from_u64(pseed);
            let t_dist = StudentT::new(6.0).unwrap();

            let mut spot = s0;
            let mut y = y0;
            let mut term_factor = 0.0_f64;
            let mut skew_factor = 0.0_f64;

            let mut exited = false;
            let mut realized = 0.0_f64;
            let mut exit_day = *step_days.last().unwrap_or(&1.0);
            let mut hit = false;
            let mut roc_trace = vec![0.0_f64; n_steps];

            for st in 0..n_steps {
                let dt = step_dt_tr[st];
                let sqrt_dt = dt.sqrt();
                let z_s = t_dist.sample(&mut rng) * t_scale;
                let z_v: f64 = StandardNormal.sample(&mut rng);
                let rho = if z_s < 0.0 { rho_down } else { rho_up };

                let iv_atm_cur = y.exp().clamp(0.04, 2.50);
                let sig_real = (iv_atm_cur * rv_iv).clamp(0.03, 2.50);

                let pois = Poisson::new((lambda_j * dt).max(1e-12)).unwrap();
                let n_jumps = pois.sample(&mut rng) as usize;
                let mut jump_sum = 0.0_f64;
                for _ in 0..n_jumps {
                    let jz: f64 = StandardNormal.sample(&mut rng);
                    jump_sum += mu_j + sigma_j * jz;
                }

                spot *= ((-0.5 * sig_real * sig_real - lambda_j * k_j) * dt
                    + sig_real * sqrt_dt * z_s
                    + jump_sum)
                    .exp();

                let w_v = rho * z_s + (1.0 - rho * rho).max(0.0).sqrt() * z_v;
                y += kappa_v * (y0 - y) * dt + vol_of_vol * sqrt_dt * w_v;
                let z_term: f64 = StandardNormal.sample(&mut rng);
                let z_skew: f64 = StandardNormal.sample(&mut rng);
                term_factor = 0.92 * term_factor + 0.012 * sqrt_dt * z_term;
                skew_factor = 0.92 * skew_factor + 0.015 * sqrt_dt * z_skew;

                let elapsed_tr = step_days[st] / TRADING_DAYS_PER_YEAR;
                let elapsed_cal = step_dt_cal[..=st].iter().sum::<f64>();
                let log_m = (spot / s0).ln();
                let atm_mult = y.exp().clamp(0.04, 2.50) / iv_atm_e1.max(0.04);

                let mut net_pnl = 0.0_f64;
                let ratio_base = st * n_legs;
                for i in 0..n_legs {
                    let q = qty_signed[i];
                    if q == 0 { continue; }
                    let t_rem_tr = (t_tr[i] - elapsed_tr).max(0.0);
                    let t_rem_cal = (t_cal[i] - elapsed_cal).max(0.0);
                    let fwd = f0[i] * spot / (s0 * (carry[i] * elapsed_cal).exp());
                    let term_w = (t_rem_tr / 0.12).sqrt().min(1.5) - 1.0;
                    let moneyness = (k[i] / spot).ln();
                    let iv_leg = (iv_entry[i] * atm_ratios_flat[ratio_base + i] * atm_mult
                        - stickiness * skew_slope[i] * log_m
                        + term_factor * term_w
                        + skew_factor * moneyness)
                        .clamp(0.04, 2.50);
                    let val = 100.0 * black76_price_scalar(fwd, k[i], t_rem_tr, t_rem_cal, r, iv_leg, is_call[i]);
                    let leg_pnl = (q as f64) * val - exec_entry_usd[i] - (q.abs() as f64) * exit_slip_fee_usd[i];
                    net_pnl += leg_pnl;
                }

                if !exited {
                    if net_pnl >= target_usd {
                        exited = true;
                        hit = true;
                        realized = net_pnl;
                        exit_day = step_days[st];
                    } else if stop_loss_usd < 0.0 && net_pnl <= stop_loss_usd {
                        exited = true;
                        realized = net_pnl;
                        exit_day = step_days[st];
                    } else if st + 1 == n_steps {
                        realized = net_pnl;
                        exit_day = step_days[st];
                    }
                }
                let shown = if exited { realized } else { net_pnl };
                roc_trace[st] = 100.0 * shown / bpr.max(1.0);
            }

            let z_t = (spot / s0).ln() * s0 / sigma_h.max(1e-6);
            let iv_ratio = y.exp().clamp(0.04, 2.50) / iv_atm_e1.max(0.04);
            (realized, exit_day, hit, z_t, iv_ratio, roc_trace)
        })
        .collect();

    let mut realized_pnl = Vec::with_capacity(n_paths);
    let mut exit_days = Vec::with_capacity(n_paths);
    let mut hit_flags = Vec::with_capacity(n_paths);
    let mut terminal_z = Vec::with_capacity(n_paths);
    let mut terminal_iv_ratio = Vec::with_capacity(n_paths);
    let mut pnl_grid_flat = Vec::with_capacity(n_paths * n_steps);
    let mut sampled_paths = Vec::with_capacity(n_sample_paths.min(n_paths));
    let sample_stride = (n_paths / n_sample_paths.max(1)).max(1);

    for (idx, (rp, ed, hf, zt, ivr, trace)) in path_results.into_iter().enumerate() {
        realized_pnl.push(rp);
        exit_days.push(ed);
        hit_flags.push(hf);
        terminal_z.push(zt);
        terminal_iv_ratio.push(ivr);
        if sampled_paths.len() < n_sample_paths && idx % sample_stride == 0 {
            sampled_paths.push(trace.clone());
        }
        pnl_grid_flat.extend_from_slice(&trace);
    }

    Ok((realized_pnl, exit_days, hit_flags, terminal_z, terminal_iv_ratio, pnl_grid_flat, sampled_paths))
}

#[inline(always)]
fn interp_total_var_rs(exp_t_tr: &[f64], exp_atm_iv: &[f64], t_query: f64) -> f64 {
    if t_query <= 0.0 || exp_t_tr.is_empty() {
        return 0.0;
    }
    let mut prev_t = 0.0_f64;
    let mut prev_v = 0.0_f64;
    for i in 0..exp_t_tr.len() {
        let ti = exp_t_tr[i];
        let ivi = exp_atm_iv[i];
        let vi = ivi * ivi * ti;
        if t_query <= ti {
            let dt = ti - prev_t;
            if dt <= 1e-12 {
                return vi;
            }
            let frac = (t_query - prev_t) / dt;
            return prev_v + frac * (vi - prev_v);
        }
        prev_t = ti;
        prev_v = vi;
    }
    let last_iv = exp_atm_iv[exp_atm_iv.len() - 1];
    prev_v + last_iv * last_iv * (t_query - prev_t)
}

#[inline(always)]
fn compute_two_way_atm_ratio_rs(
    exp_t_tr: &[f64],
    exp_atm_iv: &[f64],
    target_t_tr: f64,
    tau_h_tr: f64,
) -> f64 {
    if tau_h_tr <= 1e-12 || target_t_tr <= tau_h_tr + 1e-9 || exp_t_tr.is_empty() {
        return 1.0;
    }
    let v_target = interp_total_var_rs(exp_t_tr, exp_atm_iv, target_t_tr);
    let v_h = interp_total_var_rs(exp_t_tr, exp_atm_iv, tau_h_tr);
    let dt_rem = target_t_tr - tau_h_tr;
    let v_fwd = (v_target - v_h).max((0.04 * 0.04) * dt_rem);
    let iv_0 = (v_target.max(1e-12) / target_t_tr).sqrt();
    let iv_fwd = (v_fwd / dt_rem).sqrt();
    (iv_fwd / iv_0.max(1e-6)).clamp(0.50, 2.00)
}

#[inline(always)]
fn exec_price_rs(bid: f64, ask: f64, mid: f64, is_buy: bool, phi: f64) -> f64 {
    let hs = 0.5 * (ask - bid).max(0.0);
    if is_buy { mid + phi * hs } else { mid - phi * hs }
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn build_bpr_stress_rs(
    f0: Vec<f64>,
    k: Vec<f64>,
    t_tr: Vec<f64>,
    t_cal: Vec<f64>,
    iv0: Vec<f64>,
    carry: Vec<f64>,
    exec_buy: Vec<f64>,
    exec_sell: Vec<f64>,
    half_spread: Vec<f64>,
    is_call: Vec<bool>,
    g_stress: Vec<f64>,
    shocks: Vec<f64>,
    s0: f64,
    rate: f64,
    tau_e1_tr: f64,
    tau_e1_cal: f64,
    phi_exit: f64,
    fee_per_side: f64,
) -> PyResult<(Vec<f64>, Vec<f64>)> {
    let nc = f0.len();
    let n_spots = g_stress.len();
    let n_shocks = shocks.len();
    let n_stress = n_spots * n_shocks;
    let mut stress_p = vec![0.0_f64; n_stress * nc];
    let mut stress_m = vec![0.0_f64; n_stress * nc];

    let t_rem_tr: Vec<f64> = t_tr.iter().map(|&t| (t - tau_e1_tr).max(0.0)).collect();
    let t_rem_cal: Vec<f64> = t_cal.iter().map(|&t| (t - tau_e1_cal).max(0.0)).collect();
    let carry_disc: Vec<f64> = carry.iter().map(|&c| (c * tau_e1_cal).exp()).collect();
    let buy_cost: Vec<f64> = (0..nc)
        .map(|i| 100.0 * exec_buy[i] + 100.0 * phi_exit * half_spread[i] + 2.0 * fee_per_side)
        .collect();
    let sell_net: Vec<f64> = (0..nc)
        .map(|i| 100.0 * exec_sell[i] - 100.0 * phi_exit * half_spread[i] - 2.0 * fee_per_side)
        .collect();

    let rows: Vec<(Vec<f64>, Vec<f64>)> = (0..n_stress)
        .into_par_iter()
        .map(|row_i| {
            let spot_g = g_stress[row_i / n_shocks];
            let shock = shocks[row_i % n_shocks];
            let mut rp = vec![0.0_f64; nc];
            let mut rm = vec![0.0_f64; nc];
            for i in 0..nc {
                let fwd = (f0[i] * spot_g) / (s0 * carry_disc[i]);
                let iv = (iv0[i] + shock).clamp(0.04, 2.50);
                let val = 100.0 * black76_price_scalar(fwd, k[i], t_rem_tr[i], t_rem_cal[i], rate, iv, is_call[i]);
                rp[i] = val - buy_cost[i];
                rm[i] = sell_net[i] - val;
            }
            (rp, rm)
        })
        .collect();

    for (row_i, (rp, rm)) in rows.into_iter().enumerate() {
        let start = row_i * nc;
        stress_p[start..start + nc].copy_from_slice(&rp);
        stress_m[start..start + nc].copy_from_slice(&rm);
    }
    Ok((stress_p, stress_m))
}

#[inline(always)]
fn walk_buffer_sd_rs(pnl_corr: &[f64], z_grid: &[f64], idx_start: usize, step: isize) -> f64 {
    if pnl_corr[idx_start] <= 0.0 {
        return 0.0;
    }
    let n = z_grid.len() as isize;
    let mut i = idx_start as isize;
    while i + step >= 0 && i + step < n {
        let next = (i + step) as usize;
        let cur = i as usize;
        let v0 = pnl_corr[cur];
        let v1 = pnl_corr[next];
        if v1 <= 0.0 {
            let denom = v0 - v1;
            if denom.abs() < 1e-12 {
                return z_grid[next].abs().min(3.5);
            }
            let frac = v0 / denom;
            let z_cross = z_grid[cur] + frac * (z_grid[next] - z_grid[cur]);
            return z_cross.abs().min(3.5);
        }
        i += step;
    }
    z_grid[i as usize].abs().min(3.5)
}

#[inline(always)]
fn pick_strike_rs(
    sorted_idxs: &[usize],
    strikes: &[f64],
    target_k: f64,
    min_k: f64,
    max_k: f64,
) -> Option<usize> {
    if sorted_idxs.is_empty() {
        return None;
    }
    let mut best: Option<usize> = None;
    let mut best_d = f64::INFINITY;
    for &ci in sorted_idxs {
        let sk = strikes[ci];
        if sk < min_k - 1e-6 || sk > max_k + 1e-6 {
            continue;
        }
        let d = (sk - target_k).abs();
        if d < best_d {
            best_d = d;
            best = Some(ci);
        }
    }
    best
}

fn select_evenly_spaced(v: &[usize], max_n: usize) -> Vec<usize> {
    if v.len() <= max_n || max_n == 0 {
        return v.to_vec();
    }
    if max_n == 1 {
        return vec![v[0]];
    }
    let mut out = Vec::with_capacity(max_n);
    for i in 0..max_n {
        let idx = (i * (v.len() - 1)) / (max_n - 1);
        if out.last().copied() != Some(v[idx]) {
            out.push(v[idx]);
        }
    }
    out
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn discover_rust_candidates_rs(
    exp_idx: Vec<usize>,
    strike: Vec<f64>,
    f0: Vec<f64>,
    t_tr: Vec<f64>,
    t_cal: Vec<f64>,
    iv: Vec<f64>,
    carry: Vec<f64>,
    bid: Vec<f64>,
    ask: Vec<f64>,
    mid: Vec<f64>,
    delta: Vec<f64>,
    theta_per_td: Vec<f64>,
    _volga: Vec<f64>,
    is_call: Vec<bool>,
    exp_t_tr: Vec<f64>,
    exp_t_cal: Vec<f64>,
    exp_atm_iv: Vec<f64>,
    exp_dte_tr: Vec<f64>,
    s0: f64,
    rate: f64,
    phi_entry: f64,
    phi_exit: f64,
    fee_per_side: f64,
    rv_iv_ratio: f64,
    beta_s: f64,
    bpr_min: f64,
    bpr_cap: f64,
    bpr_conservative: bool,
    velocity_on: bool,
    rho_min: f64,
    theta_min: f64,
    short_front_theta: bool,
    include_triples: bool,
    drop_anti_core: bool,
    min_legs: usize,
    max_legs: usize,
    max_qty: usize,
    hold_grid: Vec<i32>,
) -> PyResult<Vec<(Vec<(usize, i32)>, i32, String, f64)>> {
    let n_exp = exp_t_tr.len();
    let nc_all = strike.len();
    if n_exp < 2 || nc_all < 4 {
        return Ok(Vec::new());
    }

    // Sort expiration curve arrays for piecewise-linear forward-variance interpolation
    let mut curve_order: Vec<usize> = (0..n_exp).collect();
    curve_order.sort_by(|&a, &b| exp_t_tr[a].partial_cmp(&exp_t_tr[b]).unwrap_or(std::cmp::Ordering::Equal));
    let curve_t: Vec<f64> = curve_order.iter().map(|&i| exp_t_tr[i]).collect();
    let curve_iv: Vec<f64> = curve_order.iter().map(|&i| exp_atm_iv[i]).collect();

    // Per-expiration sorted strike lists for puts & calls
    let mut exp_puts: Vec<Vec<usize>> = vec![Vec::new(); n_exp];
    let mut exp_calls: Vec<Vec<usize>> = vec![Vec::new(); n_exp];
    let mut exp_counts: Vec<usize> = vec![0; n_exp];
    for i in 0..nc_all {
        let ei = exp_idx[i];
        exp_counts[ei] += 1;
        if is_call[i] {
            exp_calls[ei].push(i);
        } else {
            exp_puts[ei].push(i);
        }
    }
    for ei in 0..n_exp {
        exp_puts[ei].sort_by(|&a, &b| strike[a].partial_cmp(&strike[b]).unwrap_or(std::cmp::Ordering::Equal));
        exp_calls[ei].sort_by(|&a, &b| strike[a].partial_cmp(&strike[b]).unwrap_or(std::cmp::Ordering::Equal));
    }

    // Precompute entry exec prices & half spreads
    let mut exec_buy = vec![0.0_f64; nc_all];
    let mut exec_sell = vec![0.0_f64; nc_all];
    let mut half_sp = vec![0.0_f64; nc_all];
    let mut c_deb_p = vec![0.0_f64; nc_all];
    let mut c_deb_m = vec![0.0_f64; nc_all];
    for i in 0..nc_all {
        let hs = 0.5 * (ask[i] - bid[i]).max(0.0);
        let eb = exec_price_rs(bid[i], ask[i], mid[i], true, phi_entry);
        let es = exec_price_rs(bid[i], ask[i], mid[i], false, phi_entry);
        half_sp[i] = hs;
        exec_buy[i] = eb;
        exec_sell[i] = es;
        c_deb_p[i] = 100.0 * eb + fee_per_side;
        c_deb_m[i] = -(100.0 * es - fee_per_side);
    }

    // 61-pt z_grid on [-3.5, +3.5]
    const NZ: usize = 61;
    const ATM_IDX: usize = 30;
    const CORE_NEG_IDX: usize = 26; // z = -0.467
    const CORE_POS_IDX: usize = 34; // z = +0.467
    const STRIDE: usize = NZ * 5;
    let mut z_grid = [0.0_f64; NZ];
    for zi in 0..NZ {
        z_grid[zi] = -3.5 + (7.0 * zi as f64) / ((NZ - 1) as f64);
    }
    let sigma_scale = rv_iv_ratio.max(0.10);
    let mut w_raw = [0.0_f64; NZ];
    let mut w_sum = 0.0_f64;
    for zi in 0..NZ {
        let dz = if zi == 0 {
            0.5 * (z_grid[1] - z_grid[0])
        } else if zi == NZ - 1 {
            0.5 * (z_grid[NZ - 1] - z_grid[NZ - 2])
        } else {
            0.5 * (z_grid[zi + 1] - z_grid[zi - 1])
        };
        let dens = (-0.5 * (z_grid[zi] / sigma_scale).powi(2)).exp();
        w_raw[zi] = dens * dz;
        w_sum += w_raw[zi];
    }
    let mut w_ev = [0.0_f64; NZ];
    for zi in 0..NZ {
        w_ev[zi] = w_raw[zi] / w_sum.max(1e-12);
    }

    // Compact exact BPR stress grid (33 spots in [0.55*s0, 1.45*s0] x 3 shocks)
    const N_SPOTS_BPR: usize = 33;
    const SHOCKS: [f64; 3] = [-0.05, 0.0, 0.08];
    const N_STRESS: usize = N_SPOTS_BPR * 3;
    let mut g_stress = [0.0_f64; N_SPOTS_BPR];
    for si in 0..N_SPOTS_BPR {
        g_stress[si] = 0.55 * s0 + (0.90 * s0 * si as f64) / ((N_SPOTS_BPR - 1) as f64);
    }
    let intr_anchors = [0.01_f64, 0.4 * s0, 0.7 * s0, s0, 1.3 * s0, 1.7 * s0, 2.5 * s0];

    // Build parallel (e1_idx, h_days) jobs across the full eligible curve
    let mut jobs: Vec<(usize, i32)> = Vec::new();
    let dte_cap = if n_exp <= 4 { f64::INFINITY } else { 55.0 };
    for &h_val in &hold_grid {
        let h_f = h_val as f64;
        let elig: Vec<usize> = (0..n_exp)
            .filter(|&ei| exp_dte_tr[ei] >= h_f + 1.0 - 1e-6 && exp_dte_tr[ei] <= dte_cap)
            .collect();
        if elig.len() < 2 {
            continue;
        }
        // Keep up to 6 evenly spaced front expirations for huge chains, preserving earliest
        let front_list = if elig.len() > 7 {
            let mut fl = select_evenly_spaced(&elig[..elig.len() - 1], 6);
            if fl[0] != elig[0] {
                fl.insert(0, elig[0]);
            }
            fl
        } else {
            elig[..elig.len() - 1].to_vec()
        };
        for e1 in front_list {
            jobs.push((e1, h_val));
        }
    }

    let max_l = max_legs.min(8);
    let min_l = min_legs.max(2);
    let max_q = max_qty.min(2).max(1);
    let eff_min_bpr = bpr_min.max(1.0);

    // Parallel evaluation across (e1_idx, h_days)
    let per_job_results: Vec<Vec<(Vec<(usize, i32)>, i32, String, f64)>> = jobs
        .into_par_iter()
        .map(|(e1, h_val)| {
            let h_f = h_val as f64;
            let d1 = exp_dte_tr[e1];
            let iv_e1 = exp_atm_iv[e1];
            let tau_h_tr = h_f / TRADING_DAYS_PER_YEAR;
            let tau_h_cal = tau_h_tr * (exp_t_cal[e1] / exp_t_tr[e1].max(1e-9));
            let tau_e1_tr = exp_t_tr[e1];
            let tau_e1_cal = exp_t_cal[e1];
            let sigma_h = s0 * iv_e1 * tau_h_tr.sqrt();
            let delta_v = (0.15 * iv_e1).max(0.03);

            // Eligible back expirations
            let back_all: Vec<usize> = (0..n_exp)
                .filter(|&ei| ei > e1 && exp_dte_tr[ei] >= d1 + 4.0)
                .collect();
            if back_all.is_empty() {
                return Vec::new();
            }
            let back_list = select_evenly_spaced(&back_all, 8);
            let mut active_exps = vec![e1];
            for &bi in &back_list {
                active_exps.push(bi);
            }
            // Add triple mid/back anchors if needed
            let mut mid_cands: Vec<usize> = Vec::new();
            let mut far_cands: Vec<usize> = Vec::new();
            if include_triples && back_all.len() >= 2 {
                let mid_pool: Vec<usize> = back_all[..back_all.len() - 1].to_vec();
                mid_cands = select_evenly_spaced(&mid_pool, 4);
                let far_pool: Vec<usize> = back_all[1..].to_vec();
                far_cands = select_evenly_spaced(&far_pool, 4);
                for &x in mid_cands.iter().chain(far_cands.iter()) {
                    if !active_exps.contains(&x) {
                        active_exps.push(x);
                    }
                }
            }
            active_exps.sort_unstable();
            active_exps.dedup();

            // Precompute ATM forward-vol ratio for active expirations using full curve
            let mut ratio_by_exp = vec![1.0_f64; n_exp];
            for &ei in &active_exps {
                ratio_by_exp[ei] = compute_two_way_atm_ratio_rs(&curve_t, &curve_iv, exp_t_tr[ei], tau_h_tr);
            }

            // Build local index map for contracts in active_exps with |delta| <= 0.72
            let mut local_of = vec![usize::MAX; nc_all];
            let mut local_contracts: Vec<usize> = Vec::new();
            for &ei in &active_exps {
                let keep_all = exp_counts[ei] < 40;
                for &ci in exp_puts[ei].iter().chain(exp_calls[ei].iter()) {
                    if keep_all || delta[ci].abs() <= 0.72 {
                        local_of[ci] = local_contracts.len();
                        local_contracts.push(ci);
                    }
                }
            }
            let n_loc = local_contracts.len();
            if n_loc < 4 {
                return Vec::new();
            }

            // Build scenario matrices (61 x 5) for local contracts
            let mut pi_p = vec![0.0_f64; n_loc * STRIDE];
            let mut pi_m = vec![0.0_f64; n_loc * STRIDE];
            // Build compact BPR stress matrices (N_STRESS x n_loc) if conservative
            let mut st_p = if bpr_conservative { vec![0.0_f64; n_loc * N_STRESS] } else { Vec::new() };
            let mut st_m = if bpr_conservative { vec![0.0_f64; n_loc * N_STRESS] } else { Vec::new() };

            for (li, &ci) in local_contracts.iter().enumerate() {
                let t_rem_tr = (t_tr[ci] - tau_h_tr).max(0.0);
                let t_rem_cal = (t_cal[ci] - tau_h_cal).max(0.0);
                let carry_disc = (carry[ci] * tau_h_cal).exp();
                let iv0_c = iv[ci] * ratio_by_exp[exp_idx[ci]];
                let buy_cost = 100.0 * exec_buy[ci] + 100.0 * phi_exit * half_sp[ci] + 2.0 * fee_per_side;
                let sell_net = 100.0 * exec_sell[ci] - 100.0 * phi_exit * half_sp[ci] - 2.0 * fee_per_side;
                let base_p = li * STRIDE;
                for zi in 0..NZ {
                    let l = (z_grid[zi] * sigma_h) / s0;
                    let spot_z = s0 * l.exp();
                    let fwd_z = (f0[ci] * spot_z) / (s0 * carry_disc);
                    let ivs = [
                        iv0_c.clamp(0.04, 2.50),
                        (iv0_c + beta_s * l).clamp(0.04, 2.50),
                        (iv0_c - 0.5 * beta_s * l).clamp(0.04, 2.50),
                        (iv0_c + delta_v).clamp(0.04, 2.50),
                        (iv0_c - delta_v).clamp(0.04, 2.50),
                    ];
                    let off = base_p + zi * 5;
                    for u in 0..5 {
                        let val = 100.0 * black76_price_scalar(fwd_z, strike[ci], t_rem_tr, t_rem_cal, rate, ivs[u], is_call[ci]);
                        pi_p[off + u] = val - buy_cost;
                        pi_m[off + u] = sell_net - val;
                    }
                }
                if bpr_conservative {
                    let te_tr = (t_tr[ci] - tau_e1_tr).max(0.0);
                    let te_cal = (t_cal[ci] - tau_e1_cal).max(0.0);
                    let cd_e1 = (carry[ci] * tau_e1_cal).exp();
                    let sb = li * N_STRESS;
                    for ri in 0..N_STRESS {
                        let sp = g_stress[ri / 3];
                        let sh = SHOCKS[ri % 3];
                        let fwd_e = (f0[ci] * sp) / (s0 * cd_e1);
                        let iv_e = (iv[ci] + sh).clamp(0.04, 2.50);
                        let val_e = 100.0 * black76_price_scalar(fwd_e, strike[ci], te_tr, te_cal, rate, iv_e, is_call[ci]);
                        st_p[sb + ri] = val_e - buy_cost;
                        st_m[sb + ri] = sell_net - val_e;
                    }
                }
            }

            let sig1 = s0 * iv_e1 * (h_f.max(1.0) / TRADING_DAYS_PER_YEAR).sqrt();
            let mut best_local: Vec<(Vec<(usize, i32)>, i32, String, f64)> = Vec::new();
            let mut pnl_corr = [0.0_f64; NZ];
            let mut pnl_flat = [0.0_f64; NZ];

            let mut eval_cand = |raw: &[(usize, i32)], fam: &str| {
                // Merge duplicate contract indices
                let mut merged: Vec<(usize, i32)> = Vec::with_capacity(raw.len());
                for &(ci, q) in raw {
                    if q == 0 {
                        continue;
                    }
                    if let Some(pos) = merged.iter().position(|&(c0, _)| c0 == ci) {
                        merged[pos].1 += q;
                    } else {
                        merged.push((ci, q));
                    }
                }
                merged.retain(|&(_, q)| q != 0);
                if merged.len() < min_l || merged.len() > max_l {
                    return;
                }
                if merged.iter().any(|&(ci, q)| q.unsigned_abs() as usize > max_q || local_of[ci] == usize::MAX) {
                    return;
                }
                // C4 defined risk at every milestone expiry
                let mut c_exps: Vec<usize> = merged.iter().map(|&(ci, _)| exp_idx[ci]).collect();
                c_exps.sort_unstable();
                c_exps.dedup();
                for &ex_m in &c_exps {
                    let mut rc = 0_i32;
                    let mut rp = 0_i32;
                    for &(ci, q) in &merged {
                        if exp_idx[ci] >= ex_m {
                            if is_call[ci] { rc += q; } else { rp += q; }
                        }
                    }
                    if rc < 0 || rp < 0 {
                        return;
                    }
                }
                // Short front theta toggle
                if short_front_theta {
                    let e1_c = c_exps[0];
                    let mut has_short = false;
                    let mut f_th = 0.0_f64;
                    for &(ci, q) in &merged {
                        if exp_idx[ci] == e1_c {
                            if q < 0 { has_short = true; }
                            f_th += (q as f64) * 100.0 * theta_per_td[ci];
                        }
                    }
                    if !has_short || f_th < -1e-6 {
                        return;
                    }
                }

                // Fast ATM & core-zone vol resilience check BEFORE full 61-pt curve
                let mut atm_vals = [0.0_f64; 5];
                let mut cn_up = 0.0_f64;
                let mut cn_dn = 0.0_f64;
                let mut cp_up = 0.0_f64;
                let mut cp_dn = 0.0_f64;
                let mut cn_fl = 0.0_f64;
                let mut cn_co = 0.0_f64;
                let mut cp_fl = 0.0_f64;
                let mut cp_co = 0.0_f64;
                for &(ci, q) in &merged {
                    let li = local_of[ci];
                    let mat = if q > 0 { &pi_p } else { &pi_m };
                    let aq = q.abs() as f64;
                    let base = li * STRIDE;
                    let ao = base + ATM_IDX * 5;
                    for u in 0..5 {
                        atm_vals[u] += aq * mat[ao + u];
                    }
                    let no = base + CORE_NEG_IDX * 5;
                    cn_fl += aq * mat[no];
                    cn_co += aq * mat[no + 1];
                    cn_up += aq * mat[no + 3];
                    cn_dn += aq * mat[no + 4];
                    let po = base + CORE_POS_IDX * 5;
                    cp_fl += aq * mat[po];
                    cp_co += aq * mat[po + 1];
                    cp_up += aq * mat[po + 3];
                    cp_dn += aq * mat[po + 4];
                }
                if atm_vals[0] <= 0.0 || atm_vals[1] <= 0.0 || atm_vals[3] <= 0.0 || atm_vals[4] <= 0.0 {
                    return;
                }
                if !drop_anti_core && atm_vals[2] <= 0.0 {
                    return;
                }
                let min_core_vol = [
                    atm_vals[0], atm_vals[1], atm_vals[3], atm_vals[4],
                    cn_fl, cn_co, cn_up, cn_dn,
                    cp_fl, cp_co, cp_up, cp_dn,
                ]
                .into_iter()
                .fold(f64::INFINITY, f64::min);
                if min_core_vol <= 0.0 {
                    return;
                }

                // Full 61-pt VOL_CORR & VOL_FLAT curves
                pnl_corr.fill(0.0);
                pnl_flat.fill(0.0);
                for &(ci, q) in &merged {
                    let li = local_of[ci];
                    let mat = if q > 0 { &pi_p } else { &pi_m };
                    let aq = q.abs() as f64;
                    let base = li * STRIDE;
                    for zi in 0..NZ {
                        let off = base + zi * 5;
                        pnl_flat[zi] += aq * mat[off];
                        pnl_corr[zi] += aq * mat[off + 1];
                    }
                }
                let dn_buf = walk_buffer_sd_rs(&pnl_corr, &z_grid, ATM_IDX, -1);
                let up_buf = walk_buffer_sd_rs(&pnl_corr, &z_grid, ATM_IDX, 1);
                let sym_buf = dn_buf.min(up_buf);
                if sym_buf < 0.75 {
                    return;
                }
                let mut ev_corr = 0.0_f64;
                let mut ev_flat = 0.0_f64;
                let mut win_p = 0.0_f64;
                for zi in 0..NZ {
                    ev_corr += w_ev[zi] * pnl_corr[zi];
                    ev_flat += w_ev[zi] * pnl_flat[zi];
                    if pnl_corr[zi] > 0.0 {
                        win_p += w_ev[zi];
                    }
                }
                let ev_usd = 0.70 * ev_corr + 0.30 * ev_flat;
                if ev_usd <= 0.0 {
                    return;
                }

                // Exact BPR check (B1 debit, B2 intrinsic on leg strikes + anchors, B3 stress)
                let mut debit = 0.0_f64;
                for &(ci, q) in &merged {
                    if q > 0 {
                        debit += (q as f64) * c_deb_p[ci];
                    } else {
                        debit += ((-q) as f64) * c_deb_m[ci];
                    }
                }
                let mut bpr = eff_min_bpr.max(debit);
                if bpr > bpr_cap + 1e-4 {
                    return;
                }
                for &g_sp in intr_anchors.iter() {
                    let mut intr = 0.0_f64;
                    for &(ci, q) in &merged {
                        let pay = if is_call[ci] { (g_sp - strike[ci]).max(0.0) } else { (strike[ci] - g_sp).max(0.0) };
                        intr += (q as f64) * 100.0 * pay;
                    }
                    let req = debit - intr;
                    if req > bpr { bpr = req; }
                }
                for &(c_k, _) in &merged {
                    let g_sp = strike[c_k];
                    let mut intr = 0.0_f64;
                    for &(ci, q) in &merged {
                        let pay = if is_call[ci] { (g_sp - strike[ci]).max(0.0) } else { (strike[ci] - g_sp).max(0.0) };
                        intr += (q as f64) * 100.0 * pay;
                    }
                    let req = debit - intr;
                    if req > bpr { bpr = req; }
                }
                if bpr > bpr_cap + 1e-4 {
                    return;
                }
                if bpr_conservative {
                    for ri in 0..N_STRESS {
                        let mut pnl_e = 0.0_f64;
                        for &(ci, q) in &merged {
                            let li = local_of[ci];
                            let aq = q.abs() as f64;
                            let sb = li * N_STRESS + ri;
                            pnl_e += if q > 0 { aq * st_p[sb] } else { aq * st_m[sb] };
                        }
                        let req = -pnl_e;
                        if req > bpr {
                            bpr = req;
                            if bpr > bpr_cap + 1e-4 {
                                return;
                            }
                        }
                    }
                }
                if velocity_on {
                    let mut g_th = 0.0_f64;
                    for &(ci, q) in &merged {
                        g_th += (q as f64) * 100.0 * theta_per_td[ci];
                    }
                    if atm_vals[0] < rho_min * bpr || g_th < theta_min * bpr {
                        return;
                    }
                }

                let bpr_val = bpr.max(1.0);
                let ret_roc = 100.0 * atm_vals[0] / bpr_val;
                let ev_roc = 100.0 * ev_usd / bpr_val;
                let worst_vol_roc = 100.0 * min_core_vol / bpr_val;
                let max_buf = dn_buf.max(up_buf);
                let j = sym_buf.min(2.5) * 25.0
                    + max_buf.min(3.0) * 6.0
                    + ev_roc.min(25.0) * 8.0
                    + ret_roc.min(40.0) * 2.5
                    + (100.0 * win_p) * 0.45
                    + worst_vol_roc.clamp(-10.0, 25.0) * 4.5;

                merged.sort_by_key(|&(ci, _)| ci);
                best_local.push((merged, h_val, fam.to_string(), j));
            };

            let p1 = &exp_puts[e1];
            let c1 = &exp_calls[e1];

            // 1. DoubleDiag (4L), 2. RatioDiag (4L), 3. Flyagonal (5L), 4. Flydagonal (8L)
            for &e2 in &back_list {
                let p2 = &exp_puts[e2];
                let c2 = &exp_calls[e2];
                // 1. DoubleDiag
                for &a_in in &[0.45, 0.75, 1.05] {
                    for &w_add in &[0.20, 0.50, 0.85] {
                        if let (Some(sp), Some(sc), Some(lp), Some(lc)) = (
                            pick_strike_rs(p1, &strike, s0 - a_in * sig1, -1.0, f64::INFINITY),
                            pick_strike_rs(c1, &strike, s0 + a_in * sig1, -1.0, f64::INFINITY),
                            pick_strike_rs(p2, &strike, s0 - (a_in + w_add) * sig1, -1.0, f64::INFINITY),
                            pick_strike_rs(c2, &strike, s0 + (a_in + w_add) * sig1, -1.0, f64::INFINITY),
                        ) {
                            eval_cand(&[(sp, -1), (sc, -1), (lp, 1), (lc, 1)], "DoubleDiag");
                            if max_q >= 2 {
                                eval_cand(&[(sp, -1), (sc, -1), (lp, 2), (lc, 2)], "RatioDiag");
                            }
                        }
                    }
                }
                // 3. Flyagonal (1/-2/1 Call BWB + Put Diag)
                if max_q >= 2 {
                    for &k1_off in &[-0.1, 0.15] {
                        for &w1 in &[0.70, 1.00] {
                            for &w2 in &[1.05, 1.45] {
                                if let Some(ck1) = pick_strike_rs(c1, &strike, s0 + k1_off * sig1, -1.0, f64::INFINITY) {
                                    if let Some(ck2) = pick_strike_rs(c1, &strike, strike[ck1] + w1 * sig1, strike[ck1] + 1e-3, f64::INFINITY) {
                                        if let (Some(ck3), Some(sp), Some(lp)) = (
                                            pick_strike_rs(c1, &strike, strike[ck2] + w2 * sig1, strike[ck2] + 1e-3, f64::INFINITY),
                                            pick_strike_rs(p1, &strike, s0 - 0.65 * sig1, -1.0, f64::INFINITY),
                                            pick_strike_rs(p2, &strike, s0 - 1.05 * sig1, -1.0, f64::INFINITY),
                                        ) {
                                            eval_cand(&[(ck1, 1), (ck2, -2), (ck3, 1), (sp, -1), (lp, 1)], "Flyagonal");
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                // 4. Flydagonal (8L)
                if let (Some(pa), Some(ca)) = (
                    pick_strike_rs(p1, &strike, s0, -1.0, f64::INFINITY),
                    pick_strike_rs(c1, &strike, s0, -1.0, f64::INFINITY),
                ) {
                    let k_atm = strike[pa];
                    for &fw in &[0.75, 1.05, 1.35] {
                        if let (Some(pw), Some(cw)) = (
                            pick_strike_rs(p1, &strike, k_atm - fw * sig1, -1.0, k_atm - 1e-3),
                            pick_strike_rs(c1, &strike, k_atm + fw * sig1, k_atm + 1e-3, f64::INFINITY),
                        ) {
                            for &og in &[0.35, 0.70] {
                                if let (Some(pos), Some(cos)) = (
                                    pick_strike_rs(p1, &strike, strike[pw] - og * sig1, -1.0, strike[pw] - 1e-3),
                                    pick_strike_rs(c1, &strike, strike[cw] + og * sig1, strike[cw] + 1e-3, f64::INFINITY),
                                ) {
                                    if let (Some(pol), Some(col)) = (
                                        pick_strike_rs(p2, &strike, strike[pos] - 0.20 * sig1, -1.0, f64::INFINITY),
                                        pick_strike_rs(c2, &strike, strike[cos] + 0.20 * sig1, -1.0, f64::INFINITY),
                                    ) {
                                        eval_cand(
                                            &[(pw, 1), (pa, -1), (ca, -1), (cw, 1), (pos, -1), (pol, 1), (cos, -1), (col, 1)],
                                            "Flydagonal",
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // 5. IC+DualCal (8L 3-exp) & 6. SplitDiag (4L 3-exp)
            if include_triples && !mid_cands.is_empty() && !far_cands.is_empty() {
                for &t2 in &mid_cands {
                    let p2 = &exp_puts[t2];
                    let c2 = &exp_calls[t2];
                    for &t3 in &far_cands {
                        if exp_dte_tr[t3] <= exp_dte_tr[t2] + 2.0 {
                            continue;
                        }
                        let p3 = &exp_puts[t3];
                        let c3 = &exp_calls[t3];
                        // IC + DualCal
                        for &ic_in in &[0.60, 0.90] {
                            for &ic_w in &[0.45, 0.85] {
                                if let (Some(ps), Some(cs)) = (
                                    pick_strike_rs(p1, &strike, s0 - ic_in * sig1, -1.0, f64::INFINITY),
                                    pick_strike_rs(c1, &strike, s0 + ic_in * sig1, -1.0, f64::INFINITY),
                                ) {
                                    if let (Some(pl), Some(cl)) = (
                                        pick_strike_rs(p1, &strike, strike[ps] - ic_w * sig1, -1.0, strike[ps] - 1e-3),
                                        pick_strike_rs(c1, &strike, strike[cs] + ic_w * sig1, strike[cs] + 1e-3, f64::INFINITY),
                                    ) {
                                        for &coff in &[0.95, 1.30] {
                                            if let (Some(pt2), Some(ct2)) = (
                                                pick_strike_rs(p2, &strike, s0 - coff * sig1, -1.0, f64::INFINITY),
                                                pick_strike_rs(c2, &strike, s0 + coff * sig1, -1.0, f64::INFINITY),
                                            ) {
                                                if let (Some(pt3), Some(ct3)) = (
                                                    pick_strike_rs(p3, &strike, strike[pt2], -1.0, f64::INFINITY),
                                                    pick_strike_rs(c3, &strike, strike[ct2], -1.0, f64::INFINITY),
                                                ) {
                                                    eval_cand(
                                                        &[(pl, 1), (ps, -1), (cs, -1), (cl, 1), (pt2, -1), (pt3, 1), (ct2, -1), (ct3, 1)],
                                                        "IC+DualCal",
                                                    );
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        // SplitDiag
                        for &a_in in &[0.0, 0.55, 0.90] {
                            for &w_add in &[0.25, 0.65] {
                                if let (Some(sp), Some(sc), Some(lp), Some(lc)) = (
                                    pick_strike_rs(p1, &strike, s0 - a_in * sig1, -1.0, f64::INFINITY),
                                    pick_strike_rs(c1, &strike, s0 + a_in * sig1, -1.0, f64::INFINITY),
                                    pick_strike_rs(p2, &strike, s0 - (a_in + w_add) * sig1, -1.0, f64::INFINITY),
                                    pick_strike_rs(c3, &strike, s0 + (a_in + w_add) * sig1, -1.0, f64::INFINITY),
                                ) {
                                    eval_cand(&[(sp, -1), (sc, -1), (lp, 1), (lc, 1)], "SplitDiag");
                                }
                            }
                        }
                    }
                }
            }

            best_local
        })
        .collect();

    // Merge, deduplicate by canonical (leg list), and keep top 80 diverse across families
    use std::collections::HashMap;
    let mut best_by_sig: HashMap<Vec<(usize, i32)>, (i32, String, f64)> = HashMap::new();
    for bucket in per_job_results {
        for (legs, h_val, fam, j) in bucket {
            best_by_sig
                .entry(legs)
                .and_modify(|e| {
                    if j > e.2 {
                        *e = (h_val, fam.clone(), j);
                    }
                })
                .or_insert((h_val, fam, j));
        }
    }

    let mut by_fam: HashMap<String, Vec<(Vec<(usize, i32)>, i32, String, f64)>> = HashMap::new();
    for (legs, (h_val, fam, j)) in best_by_sig {
        by_fam.entry(fam.clone()).or_default().push((legs, h_val, fam, j));
    }
    for v in by_fam.values_mut() {
        v.sort_by(|a, b| b.3.partial_cmp(&a.3).unwrap_or(std::cmp::Ordering::Equal));
    }
    let mut fam_keys: Vec<String> = by_fam.keys().cloned().collect();
    fam_keys.sort_by(|a, b| {
        let ja = by_fam[a][0].3;
        let jb = by_fam[b][0].3;
        jb.partial_cmp(&ja).unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut out: Vec<(Vec<(usize, i32)>, i32, String, f64)> = Vec::with_capacity(80);
    let mut round = 0_usize;
    while out.len() < 80 {
        let mut added = false;
        for fk in &fam_keys {
            if let Some(item) = by_fam[fk].get(round) {
                out.push(item.clone());
                added = true;
                if out.len() >= 80 {
                    break;
                }
            }
        }
        if !added {
            break;
        }
        round += 1;
    }
    out.sort_by(|a, b| b.3.partial_cmp(&a.3).unwrap_or(std::cmp::Ordering::Equal));
    Ok(out)
}

#[pymodule]
fn spx_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(black76_batch_rs, m)?)?;
    m.add_function(wrap_pyfunction!(implied_vol_batch_rs, m)?)?;
    m.add_function(wrap_pyfunction!(build_scenario_matrices_rs, m)?)?;
    m.add_function(wrap_pyfunction!(eval_bpr_stress_max_rs, m)?)?;
    m.add_function(wrap_pyfunction!(build_bpr_stress_rs, m)?)?;
    m.add_function(wrap_pyfunction!(discover_rust_candidates_rs, m)?)?;
    m.add_function(wrap_pyfunction!(verify_fine_grid_rs, m)?)?;
    m.add_function(wrap_pyfunction!(run_mc_paths_rs, m)?)?;
    Ok(())
}
