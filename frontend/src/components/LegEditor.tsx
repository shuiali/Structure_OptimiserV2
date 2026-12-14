import React, { useMemo } from 'react';
import { Plus, RotateCcw, Trash2 } from 'lucide-react';
import {
  CONTRACT_MULT,
  ChainSnapshot,
  ExpirationSlice,
  Leg,
  OptionContract,
  OptionType,
  black76Greeks,
  getFrontSliceInfo,
  projectForward,
  projectLegIv,
} from '../math/black76';

interface LegEditorProps {
  chain: ChainSnapshot;
  legs: Leg[];
  onChangeLegs: (next: Leg[]) => void;
  daysForward: number;
  beta: number;
  globalIvOffset: number;
  optionstratMode: boolean;
}

function contractToLeg(c: OptionContract, qty: number, prevEnabled = true): Leg {
  return {
    symbol: c.symbol,
    streamer_symbol: c.streamer_symbol,
    expiration: c.expiration,
    dte: c.dte,
    strike: c.strike,
    option_type: c.option_type,
    qty,
    bid: c.bid,
    ask: c.ask,
    mid: c.mid,
    entry_price: c.mid,
    iv: c.iv,
    iv_offset: 0,
    forward: c.forward,
    exp_atm_iv: c.exp_atm_iv,
    delta: c.delta,
    gamma: c.gamma,
    theta: c.theta,
    vega: c.vega,
    weighted_vega: c.weighted_vega,
    volga: c.volga,
    open_interest: c.open_interest,
    enabled: prevEnabled,
  };
}

function findContractInSlice(
  slice: ExpirationSlice,
  optType: OptionType,
  targetStrike: number
): OptionContract | undefined {
  const cands = slice.contracts.filter((c) => c.option_type === optType);
  if (cands.length === 0) return undefined;
  let best = cands[0];
  let bestDist = Math.abs(best.strike - targetStrike);
  for (const c of cands) {
    const d = Math.abs(c.strike - targetStrike);
    if (d < bestDist) {
      best = c;
      bestDist = d;
    }
  }
  return best;
}

export const LegEditor: React.FC<LegEditorProps> = ({
  chain,
  legs,
  onChangeLegs,
  daysForward,
  beta,
  globalIvOffset,
  optionstratMode,
}) => {
  const { frontDte, frontAtmIv } = useMemo(() => getFrontSliceInfo(legs, 7, 0.16), [legs]);

  const expByDate = useMemo(() => {
    const map = new Map<string, ExpirationSlice>();
    for (const e of chain.expirations) map.set(e.expiration, e);
    return map;
  }, [chain.expirations]);

  const updateLeg = (idx: number, patch: Partial<Leg>) => {
    const next = legs.map((l, i) => (i === idx ? { ...l, ...patch } : l));
    onChangeLegs(next);
  };

  const swapContract = (idx: number, newExp: string, newStrike: number, newType: OptionType) => {
    const slice = expByDate.get(newExp) || chain.expirations[0];
    if (!slice) return;
    const match = findContractInSlice(slice, newType, newStrike);
    if (!match) return;
    const cur = legs[idx];
    const next = legs.map((l, i) => (i === idx ? contractToLeg(match, cur.qty, cur.enabled) : l));
    onChangeLegs(next);
  };

  const adjustQty = (idx: number, delta: number) => {
    const cur = legs[idx];
    let q = cur.qty + delta;
    if (q === 0) q = delta > 0 ? 1 : -1;
    updateLeg(idx, { qty: q });
  };

  const deleteLeg = (idx: number) => {
    onChangeLegs(legs.filter((_, i) => i !== idx));
  };

  const addLeg = () => {
    if (chain.expirations.length === 0) return;
    const slice = chain.expirations[Math.min(1, chain.expirations.length - 1)];
    const atm = findContractInSlice(slice, 'C', chain.effective_spot);
    if (!atm) return;
    onChangeLegs([...legs, contractToLeg(atm, 1, true)]);
  };

  const resetAllLegIv = () => {
    onChangeLegs(legs.map((l) => ({ ...l, iv_offset: 0, entry_price: l.mid })));
  };

  const netEntry = useMemo(
    () => legs.reduce((acc, l) => (l.enabled ? acc + l.qty * CONTRACT_MULT * l.entry_price : acc), 0),
    [legs]
  );

  return (
    <div className="flex flex-col bg-[#0b1019] border-t border-slate-800/90 h-full min-h-0">
      {/* Header Bar */}
      <div className="flex items-center justify-between px-3 py-1.5 border-b border-slate-800/80 bg-[#0d1420]">
        <div className="flex items-center gap-3">
          <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-300">
            Interactive Leg Editor ({legs.filter((l) => l.enabled).length}/{legs.length} Active)
          </span>
          <span className="text-[11px] font-mono text-slate-400">
            Net Entry:{' '}
            <span className={netEntry > 0 ? 'text-amber-300' : 'text-emerald-400'}>
              {netEntry >= 0 ? `Debit $${Math.round(netEntry).toLocaleString()}` : `Credit $${Math.round(-netEntry).toLocaleString()}`}
            </span>
          </span>
        </div>
        <div className="flex items-center gap-2">
          <button
            onClick={resetAllLegIv}
            className="flex items-center gap-1 px-2 py-0.5 text-[11px] text-slate-400 hover:text-slate-100 border border-slate-800 hover:border-slate-700 rounded cursor-pointer"
            title="Reset all leg IV offsets and entry prices to market mid"
          >
            <RotateCcw className="w-3 h-3" />
            Reset All IV/Entry
          </button>
          <button
            onClick={addLeg}
            className="flex items-center gap-1 px-2.5 py-0.5 text-[11px] font-medium bg-cyan-500/15 hover:bg-cyan-500/25 text-cyan-300 border border-cyan-500/40 rounded cursor-pointer"
          >
            <Plus className="w-3 h-3" />
            Add Leg
          </button>
        </div>
      </div>

      {/* Table */}
      <div className="flex-1 overflow-auto min-h-0">
        <table className="w-full text-left border-collapse font-mono text-[11px]">
          <thead className="sticky top-0 z-10 bg-[#0c121e] text-[10px] uppercase tracking-wider text-slate-400 border-b border-slate-800">
            <tr>
              <th className="py-1.5 pl-3 pr-1.5 w-8">On</th>
              <th className="py-1.5 px-1.5 w-24">Qty</th>
              <th className="py-1.5 px-1.5 w-36">Expiration</th>
              <th className="py-1.5 px-1.5 w-24">Strike</th>
              <th className="py-1.5 px-1.5 w-12">Type</th>
              <th className="py-1.5 px-1.5 w-24">Entry ($)</th>
              <th className="py-1.5 px-1.5 w-28">Bid / Ask</th>
              <th className="py-1.5 px-2 min-w-[205px]">Leg IV Slider (0.1% step)</th>
              <th className="py-1.5 px-1.5 text-right">Δ</th>
              <th className="py-1.5 px-1.5 text-right">Θ/d</th>
              <th className="py-1.5 px-1.5 text-right">ν</th>
              <th className="py-1.5 px-1.5 text-right">Volga</th>
              <th className="py-1.5 pl-1 pr-3 w-8"></th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/50">
            {legs.map((leg, idx) => {
              const slice = expByDate.get(leg.expiration) || chain.expirations[0];
              const strikes = slice
                ? Array.from(
                    new Set(slice.contracts.filter((c) => c.option_type === leg.option_type).map((c) => c.strike))
                  ).sort((a, b) => a - b)
                : [leg.strike];

              const remDte = Math.max(leg.dte - daysForward, 0);
              const Trem = remDte / 365.0;
              const F = projectForward(
                leg.forward,
                chain.effective_spot,
                chain.effective_spot,
                chain.carry_rate,
                daysForward,
                leg.dte
              );
              const projIv = projectLegIv(
                leg.iv,
                leg.dte,
                frontDte,
                daysForward,
                frontAtmIv,
                leg.exp_atm_iv,
                chain.effective_spot,
                chain.effective_spot,
                optionstratMode ? 0 : beta,
                globalIvOffset,
                leg.iv_offset || 0,
                optionstratMode
              );
              const g = black76Greeks(
                F,
                chain.effective_spot,
                leg.strike,
                Trem,
                remDte,
                chain.risk_free_rate,
                projIv,
                leg.option_type
              );
              const mult = leg.qty * CONTRACT_MULT;
              const legDelta = mult * g.delta;
              const legTheta = mult * g.thetaDay;
              const legVega = mult * g.vega;
              const legVolga = mult * g.volga;

              const ivOffsetPct = Number(((leg.iv_offset || 0) * 100).toFixed(1));

              return (
                <tr
                  key={`${leg.symbol}-${idx}`}
                  className={`hover:bg-slate-800/35 transition-colors ${!leg.enabled ? 'opacity-40' : ''}`}
                >
                  {/* Enable Toggle */}
                  <td className="py-1 pl-3 pr-1.5">
                    <input
                      type="checkbox"
                      checked={leg.enabled}
                      onChange={(e) => updateLeg(idx, { enabled: e.target.checked })}
                      className="rounded border-slate-700 bg-slate-900 accent-cyan-400 cursor-pointer"
                    />
                  </td>

                  {/* Qty (-/+) */}
                  <td className="py-1 px-1.5">
                    <div className="inline-flex items-center rounded border border-slate-700/80 bg-slate-900/90 overflow-hidden">
                      <button
                        onClick={() => adjustQty(idx, -1)}
                        className="px-1.5 py-0.5 text-slate-300 hover:bg-slate-800 cursor-pointer"
                      >
                        −
                      </button>
                      <span
                        className={`px-2 py-0.5 font-semibold min-w-[28px] text-center ${
                          leg.qty > 0 ? 'text-emerald-400 bg-emerald-500/10' : 'text-rose-400 bg-rose-500/10'
                        }`}
                      >
                        {leg.qty > 0 ? `+${leg.qty}` : leg.qty}
                      </span>
                      <button
                        onClick={() => adjustQty(idx, 1)}
                        className="px-1.5 py-0.5 text-slate-300 hover:bg-slate-800 cursor-pointer"
                      >
                        +
                      </button>
                    </div>
                  </td>

                  {/* Expiration Dropdown */}
                  <td className="py-1 px-1.5">
                    <select
                      value={leg.expiration}
                      onChange={(e) => swapContract(idx, e.target.value, leg.strike, leg.option_type)}
                      className="w-full bg-slate-900 border border-slate-700/80 rounded px-1.5 py-0.5 text-slate-200 focus:outline-none focus:border-cyan-500"
                    >
                      {chain.expirations.map((e) => (
                        <option key={e.expiration} value={e.expiration}>
                          {e.expiration} ({e.dte.toFixed(0)}d)
                        </option>
                      ))}
                    </select>
                  </td>

                  {/* Strike Dropdown */}
                  <td className="py-1 px-1.5">
                    <select
                      value={leg.strike}
                      onChange={(e) => swapContract(idx, leg.expiration, Number(e.target.value), leg.option_type)}
                      className="w-full bg-slate-900 border border-slate-700/80 rounded px-1.5 py-0.5 text-slate-100 font-semibold focus:outline-none focus:border-cyan-500"
                    >
                      {strikes.map((k) => (
                        <option key={k} value={k}>
                          {k.toFixed(k % 1 === 0 ? 0 : 1)}
                        </option>
                      ))}
                    </select>
                  </td>

                  {/* C/P Toggle */}
                  <td className="py-1 px-1.5">
                    <button
                      onClick={() => swapContract(idx, leg.expiration, leg.strike, leg.option_type === 'C' ? 'P' : 'C')}
                      className={`w-9 py-0.5 rounded font-bold text-center border cursor-pointer transition-colors ${
                        leg.option_type === 'C'
                          ? 'bg-sky-500/15 text-sky-300 border-sky-500/40 hover:bg-sky-500/25'
                          : 'bg-fuchsia-500/15 text-fuchsia-300 border-fuchsia-500/40 hover:bg-fuchsia-500/25'
                      }`}
                    >
                      {leg.option_type}
                    </button>
                  </td>

                  {/* Editable Entry Price */}
                  <td className="py-1 px-1.5">
                    <input
                      type="number"
                      step="0.05"
                      min="0"
                      value={Number(leg.entry_price.toFixed(2))}
                      onChange={(e) => {
                        const v = parseFloat(e.target.value);
                        if (!Number.isNaN(v) && v >= 0) updateLeg(idx, { entry_price: v });
                      }}
                      className="w-20 bg-slate-900 border border-slate-700/80 rounded px-1.5 py-0.5 text-right text-slate-100 focus:outline-none focus:border-cyan-500"
                    />
                  </td>

                  {/* Bid / Ask */}
                  <td className="py-1 px-1.5 text-slate-400">
                    {leg.bid.toFixed(2)} / {leg.ask.toFixed(2)}
                  </td>

                  {/* Individual Leg IV Slider (0.1% step + Reset) */}
                  <td className="py-1 px-2">
                    <div className="flex items-center gap-1.5">
                      <span className="text-[10px] text-cyan-300 w-11 text-right">
                        {(projIv * 100).toFixed(1)}%
                      </span>
                      <input
                        type="range"
                        min={-15}
                        max={15}
                        step={0.1}
                        value={ivOffsetPct}
                        onChange={(e) => updateLeg(idx, { iv_offset: Number(e.target.value) / 100.0 })}
                        className="w-24 h-1.5"
                      />
                      <span
                        className={`text-[10px] w-11 ${
                          ivOffsetPct > 0
                            ? 'text-emerald-400'
                            : ivOffsetPct < 0
                            ? 'text-rose-400'
                            : 'text-slate-500'
                        }`}
                      >
                        {ivOffsetPct >= 0 ? `+${ivOffsetPct.toFixed(1)}` : ivOffsetPct.toFixed(1)}%
                      </span>
                      {Math.abs(leg.iv_offset || 0) > 1e-6 && (
                        <button
                          onClick={() => updateLeg(idx, { iv_offset: 0 })}
                          className="text-slate-400 hover:text-cyan-300 cursor-pointer"
                          title="Reset leg IV offset"
                        >
                          <RotateCcw className="w-3 h-3" />
                        </button>
                      )}
                    </div>
                  </td>

                  {/* Leg Greeks */}
                  <td className="py-1 px-1.5 text-right text-slate-200">
                    {legDelta >= 0 ? `+${legDelta.toFixed(1)}` : legDelta.toFixed(1)}
                  </td>
                  <td className={`py-1 px-1.5 text-right ${legTheta >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                    {legTheta >= 0 ? `+${legTheta.toFixed(1)}` : legTheta.toFixed(1)}
                  </td>
                  <td className="py-1 px-1.5 text-right text-slate-300">
                    {legVega >= 0 ? `+${legVega.toFixed(1)}` : legVega.toFixed(1)}
                  </td>
                  <td className="py-1 px-1.5 text-right text-cyan-300/90">
                    {legVolga >= 0 ? `+${legVolga.toFixed(1)}` : legVolga.toFixed(1)}
                  </td>

                  {/* Delete */}
                  <td className="py-1 pl-1 pr-3 text-right">
                    <button
                      onClick={() => deleteLeg(idx)}
                      className="text-slate-500 hover:text-rose-400 transition-colors cursor-pointer"
                      title="Delete leg"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </td>
                </tr>
              );
            })}
            {legs.length === 0 && (
              <tr>
                <td colSpan={13} className="py-6 text-center text-slate-500">
                  No legs in structure. Click &ldquo;Add Leg&rdquo; or select a scanned structure on the left.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
};
