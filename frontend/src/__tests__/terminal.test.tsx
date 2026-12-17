import { describe, expect, it, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import { App } from '../App';
import { PayoffChart } from '../components/PayoffChart';
import { SolverRulesPopover } from '../components/SolverRulesPopover';
import { DEFAULT_SOLVER_RULES } from '../types/terminal';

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
});
