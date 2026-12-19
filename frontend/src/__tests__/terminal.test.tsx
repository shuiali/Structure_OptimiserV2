import { describe, expect, it, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import { App } from '../App';
import { PayoffChart } from '../components/PayoffChart';
import { SolverRulesPopover } from '../components/SolverRulesPopover';
import { DiscoveryRail } from '../components/DiscoveryRail';
import { normalizeStructurePayload, upsertStructureMap } from '../hooks/useDiscoveryStream';
import { DEFAULT_SOLVER_RULES, type StructurePayload } from '../types/terminal';

describe('SPX Architect v5 Liquid Glass Terminal', () => {
  beforeEach(() => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => ({
        ok: true,
        json: async () => ({
          status: 'ok',
          has_env_tt_creds: false,
          core_engine: 'rust',
          highs_version: '1.16.0',
        }),
      }))
    );
  });

  it('HoverHud renders exactly 5 hud-row-* elements', () => {
    render(
      <PayoffChart
        legs={[
          {
            strike: 5900,
            option_type: 'P',
            qty: -1,
            bid: 24.0,
            ask: 25.0,
            mid: 24.5,
            iv: 0.16,
            forward: 5905,
            carry: 0.045,
            t_tr: 14 / 252,
            t_cal: 20 / 365,
            skew_slope: -0.001,
            exp_atm_iv: 0.16,
            expiration: '2026-01-16',
          },
          {
            strike: 5900,
            option_type: 'P',
            qty: 1,
            bid: 41.0,
            ask: 42.5,
            mid: 41.75,
            iv: 0.17,
            forward: 5915,
            carry: 0.045,
            t_tr: 35 / 252,
            t_cal: 49 / 365,
            skew_slope: -0.001,
            exp_atm_iv: 0.17,
            expiration: '2026-02-20',
          },
        ]}
        spot={5900}
        rate={0.045}
        expTTr={[14 / 252, 35 / 252]}
        expAtmIv={[0.16, 0.17]}
        bpr={1800}
        bestHoldDays={14}
        maxHoldDays={14}
        holdDays={14}
        onChangeHoldDays={() => {}}
        pricingMode="realistic"
        metric="pnl_usd"
        viewMode="curve"
        globalIvOffset={0}
        onChangeGlobalIvOffset={() => {}}
        betaS={-0.8}
        onChangeBetaS={() => {}}
        sigmaMode="cone"
        onChangeSigmaMode={() => {}}
      />
    );

    const rows = document.querySelectorAll('[data-testid^="hud-row-"]');
    expect(rows.length).toBe(5);
  });

  it('ZERO DOM elements contain deleted legacy labels or synthetic sources', () => {
    const { container } = render(<App />);
    const text = container.textContent ?? '';
    for (const forbidden of ['Engine', 'Objective', 'Hold days', 'Min DTE', 'Max DTE', 'Synthetic']) {
      expect(text).not.toContain(forbidden);
    }
  });

  it('SolverRulesPopover renders plateau slider, Max BPR, both toggles, and relaxation toggle', () => {
    const onChangeRules = vi.fn();
    const onChangeMaxBpr = vi.fn();
    render(
      <SolverRulesPopover
        rules={DEFAULT_SOLVER_RULES}
        maxBpr={null}
        onChangeRules={onChangeRules}
        onChangeMaxBpr={onChangeMaxBpr}
        onClose={() => {}}
      />
    );

    expect(screen.getByLabelText(/Plateau half-width/i)).toBeInTheDocument();
    expect(screen.getByLabelText(/Max BPR/i)).toBeInTheDocument();
    expect(screen.getByText(/Minimum return on BPR/i)).toBeInTheDocument();
    expect(screen.getByText(/Short front theta/i)).toBeInTheDocument();
    expect(screen.getByText(/Allow rule relaxation when nothing qualifies/i)).toBeInTheDocument();

    fireEvent.click(screen.getByText(/Short front theta/i));
    expect(onChangeRules).toHaveBeenCalled();
  });

  it('DiscoveryRail renders canonical backend payload and stream helper upserts better-J updates', () => {
    const raw: StructurePayload = {
      id: 'abc123',
      window: ['2026-05-15', '2026-06-19'],
      wave: 1,
      best_hold_days: 7,
      feasible_holds: [5, 7],
      legs: [
        {
          symbol: 'SPXW260515P05850000',
          expiration: '2026-05-15',
          option_type: 'P',
          strike: 5850,
          qty: -1,
          mid: 42.5,
          bid: 42.0,
          ask: 43.0,
          iv: 0.165,
          iv_cal_eq: 0.137,
          dte_trading: 10,
          dte_cal: 14,
        },
      ],
      metrics: {
        bpr: 2500,
        net_debit: 1800,
        slippage_drag_usd: 45,
        slippage_drag_pct: 1.8,
        p_atm: 320,
        ret_on_bpr_pct: 12.8,
        theta_per_day: 18.5,
        theta_over_bpr_pct: 0.74,
        plateau_sd: { down: 1.5, up: 1.8 },
        tail_2p5_down: -600,
        tail_2p5_up: -550,
        j: 110.5,
        greeks: {
          delta: 0.1,
          gamma: -0.02,
          theta: 18.5,
          vega: 12.0,
          weighted_vega: 10.5,
          volga: 0.3,
          vanna: -0.1,
        },
      },
      proof: 'optimal',
      relaxations: [{ constraint: 'plateau_sd', from: 1.8, to: 1.5 }],
      payoff_group_id: 'grp1',
      sizing: { n_for_budget: null },
    };

    const norm = normalizeStructurePayload(raw);
    expect(norm).not.toBeNull();
    expect(normalizeStructurePayload({ id: 'bad', metrics: { roc_pct: 10 } })).toBeNull();

    const upgraded = { ...raw, best_hold_days: 10, metrics: { ...raw.metrics, j: 180.0 } };
    const merged = upsertStructureMap([raw], [upgraded]);
    expect(merged.length).toBe(1);
    expect(merged[0].metrics.j).toBe(180.0);
    expect(merged[0].best_hold_days).toBe(10);

    render(
      <DiscoveryRail
        structures={merged}
        watchlist={[]}
        selectedId={null}
        pinnedGhostId={null}
        isStarred={() => false}
        onSelect={() => {}}
        onToggleStar={() => {}}
        onTogglePinGhost={() => {}}
        collapsed={false}
        onToggleCollapse={() => {}}
      />
    );
    expect(screen.getByText('+12.8%')).toBeInTheDocument();
    expect(screen.getByText('Relaxed')).toBeInTheDocument();
  });
});
