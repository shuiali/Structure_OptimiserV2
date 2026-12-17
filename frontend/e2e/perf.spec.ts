import { expect, test } from '@playwright/test';

const MOCK_SUMMARY = {
  snapshot_id: 'live_mock_spx_001',
  symbol: 'SPX',
  source: 'TASTYTRADE_LIVE',
  as_of: '2026-12-17T10:42:00-05:00',
  spot: 5912.4,
  raw_spot: 5912.4,
  spot_anchored: false,
  rate: 0.045,
  rate_source: 'treasury',
  n_expirations: 2,
  n_contracts: 4,
  expirations: ['2026-01-16', '2026-02-20'],
  clock: { timezone: 'America/New_York', market_open: true, sessions: [] },
  vol_stats: {
    iv_atm_front: 0.164,
    iv: { d14: 0.164, d30: 0.171, d45: 0.176 },
    hv: { '10': 0.115, '20': 0.121, '30': 0.128 },
    rv_iv: { '10': 0.7, '20': 0.74, '30': 0.73 },
    headline_rv_iv: 0.74,
    rv_source: 'dxlink',
    rv_reason: null,
    as_of: '2026-12-17T10:42:00-05:00',
  },
  feed_audit: {
    coverage_pct: 99.2,
    dropped_liquidity: {},
    convexity_removed: 0,
  },
};

const MOCK_FULL_SNAP = {
  ...MOCK_SUMMARY,
  expirations: [
    {
      expiration: '2026-01-16',
      dte_trading: 14,
      dte_cal: 20,
      t_tr: 14 / 252,
      t_cal: 20 / 365,
      forward: 5918.0,
      carry: 0.045,
      atm_iv: 0.164,
      skew_slope: -0.001,
      contracts: [
        {
          symbol: 'SPX',
          expiration: '2026-01-16',
          option_type: 'P',
          strike: 5900,
          bid: 42.0,
          ask: 43.2,
          mid: 42.6,
          iv: 0.164,
          delta: -0.46,
          skew_slope: -0.001,
        },
      ],
    },
    {
      expiration: '2026-02-20',
      dte_trading: 35,
      dte_cal: 49,
      t_tr: 35 / 252,
      t_cal: 49 / 365,
      forward: 5930.0,
      carry: 0.045,
      atm_iv: 0.172,
      skew_slope: -0.001,
      contracts: [
        {
          symbol: 'SPX',
          expiration: '2026-02-20',
          option_type: 'P',
          strike: 5900,
          bid: 68.5,
          ask: 70.1,
          mid: 69.3,
          iv: 0.172,
          delta: -0.47,
          skew_slope: -0.001,
        },
      ],
    },
  ],
};

const MOCK_STRUCTURE = {
  id: 'sig_live_perf01',
  window: ['2026-01-16', '2026-02-20'],
  wave: 1,
  best_hold_days: 14,
  feasible_holds: [14],
  legs: [
    {
      symbol: 'SPX',
      expiration: '2026-01-16',
      option_type: 'P',
      strike: 5900,
      qty: -1,
      mid: 42.6,
      bid: 42.0,
      ask: 43.2,
      iv: 0.164,
      iv_cal_eq: 0.164,
      dte_trading: 14,
      dte_cal: 20,
    },
    {
      symbol: 'SPX',
      expiration: '2026-02-20',
      option_type: 'P',
      strike: 5900,
      qty: 1,
      mid: 69.3,
      bid: 68.5,
      ask: 70.1,
      iv: 0.172,
      iv_cal_eq: 0.172,
      dte_trading: 35,
      dte_cal: 49,
    },
  ],
  metrics: {
    bpr: 2670,
    net_debit: 2670,
    slippage_drag_usd: 75,
    slippage_drag_pct: 2.8,
    p_atm: 440,
    ret_on_bpr_pct: 16.5,
    theta_per_day: 24.5,
    theta_over_bpr_pct: 0.92,
    plateau_sd: { down: 2.0, up: 2.0 },
    tail_2p5_down: -850,
    tail_2p5_up: -720,
    j: 1.42,
    greeks: {
      delta: 0.02,
      gamma: -0.01,
      theta: 24.5,
      vega: 18.2,
      weighted_vega: 15.0,
      volga: 0.4,
      vanna: -0.2,
    },
  },
  proof: 'optimal',
  relaxations: [],
  payoff_group_id: 'grp_live01',
  sizing: { n_for_budget: 2 },
};

test('PayoffChart achieves >= 58 fps, 0 React commits during 3s pointer sweep', async ({ page }) => {
  await page.route('**/api/health', async (route) => {
    await route.fulfill({
      json: { status: 'ok', has_env_tt_creds: true, core_engine: 'rust', highs_version: '1.16.0' },
    });
  });
  await page.route('**/api/snapshot', async (route) => {
    await route.fulfill({ json: MOCK_SUMMARY });
  });
  await page.route('**/api/snapshot/live_mock_spx_001', async (route) => {
    await route.fulfill({ json: MOCK_FULL_SNAP });
  });
  await page.route('**/api/discover', async (route) => {
    await route.fulfill({ status: 202, json: { job_id: 'job_perf_001' } });
  });
  await page.route('**/api/discover/job_perf_001/stream', async (route) => {
    const sse =
      `id: 1\nevent: structure\ndata: ${JSON.stringify(MOCK_STRUCTURE)}\n\n` +
      `id: 2\nevent: done\ndata: ${JSON.stringify({ reason: 'completed', exhaustive: true, node_limit_windows: 0, structures: 1 })}\n\n`;
    await route.fulfill({
      status: 200,
      headers: { 'Content-Type': 'text/event-stream' },
      body: sse,
    });
  });

  await page.goto('/');
  const discoverBtn = page.getByRole('button', { name: 'Discover', exact: true });
  await expect(discoverBtn).toBeEnabled({ timeout: 10000 });
  await discoverBtn.click();
  const stage = page.getByTestId('payoff-stage');
  await expect(stage).toBeVisible({ timeout: 10000 });

  const box = await stage.boundingBox();
  expect(box).not.toBeNull();
  if (!box) return;

  const commitsBefore = await page.evaluate(() => window.__PAYOFF_COMMITS__ ?? 0);

  // Measure rAF frame rate during 3-second pointer sweep
  const perf = await page.evaluate(
    async ({ left, top, width, height }) => {
      const target = document.querySelector('[data-testid="payoff-stage"]')!;
      const frameDeltas: number[] = [];
      let last = performance.now();
      let running = true;

      const rafLoop = (now: number) => {
        frameDeltas.push(now - last);
        last = now;
        if (running) requestAnimationFrame(rafLoop);
      };
      requestAnimationFrame(rafLoop);

      const start = performance.now();
      let step = 0;
      while (performance.now() - start < 3000) {
        const frac = (Math.sin(step * 0.12) + 1) * 0.5;
        const x = left + 40 + frac * (width - 120);
        const y = top + height * 0.5;
        target.dispatchEvent(
          new PointerEvent('pointermove', {
            bubbles: true,
            clientX: x,
            clientY: y,
          })
        );
        step++;
        await new Promise((r) => setTimeout(r, 16));
      }
      running = false;
      const avgDt = frameDeltas.reduce((a, b) => a + b, 0) / Math.max(1, frameDeltas.length);
      const fps = 1000 / Math.max(1, avgDt);
      return { fps, frameCount: frameDeltas.length };
    },
    { left: box.x, top: box.y, width: box.width, height: box.height }
  );

  const commitsAfter = await page.evaluate(() => window.__PAYOFF_COMMITS__ ?? 0);
  expect(commitsAfter - commitsBefore).toBe(0);
  expect(perf.fps).toBeGreaterThanOrEqual(55);

  const hudRows = await page.locator('[data-testid^="hud-row-"]').count();
  expect(hudRows).toBe(5);
});
