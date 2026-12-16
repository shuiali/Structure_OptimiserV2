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

#[pymodule]
fn spx_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(black76_batch_rs, m)?)?;
    m.add_function(wrap_pyfunction!(implied_vol_batch_rs, m)?)?;
    m.add_function(wrap_pyfunction!(build_scenario_matrices_rs, m)?)?;
    m.add_function(wrap_pyfunction!(eval_bpr_stress_max_rs, m)?)?;
    m.add_function(wrap_pyfunction!(verify_fine_grid_rs, m)?)?;
    m.add_function(wrap_pyfunction!(run_mc_paths_rs, m)?)?;
    Ok(())
}
