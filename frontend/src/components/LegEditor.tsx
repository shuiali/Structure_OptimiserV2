import React from 'react';
import { Plus, Trash2 } from 'lucide-react';
import type { ChainExpiration, EditableLeg } from '../types/terminal';
import type { OptionType } from '../math/black76';

interface LegEditorProps {
  legs: EditableLeg[];
  expirations: ChainExpiration[];
  onChangeLegs: (next: EditableLeg[]) => void;
}

export const LegEditor: React.FC<LegEditorProps> = ({
  legs,
  expirations,
  onChangeLegs,
}) => {
  const updateLeg = (uid: string, patch: Partial<EditableLeg>) => {
    onChangeLegs(legs.map((l) => (l.uid === uid ? { ...l, ...patch } : l)));
  };

  const handleAddLeg = () => {
    const exp = expirations[0];
    if (!exp || exp.contracts.length === 0) return;
    const midContract = exp.contracts[Math.floor(exp.contracts.length / 2)];
    const newLeg: EditableLeg = {
      uid: `leg_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
      symbol: midContract.symbol,
      expiration: exp.expiration,
      option_type: midContract.option_type,
      strike: midContract.strike,
      qty: 1,
      bid: midContract.bid,
      ask: midContract.ask,
      mid: midContract.mid,
      iv: midContract.iv,
      entry_price: midContract.mid,
      iv_offset: 0,
      enabled: true,
    };
    onChangeLegs([...legs, newLeg]);
  };

  return (
    <div className="glass-panel flex flex-col overflow-hidden p-3 text-[12px]">
      <div className="mb-2 flex items-center justify-between">
        <span className="font-semibold text-[#F2F4F8]">
          Legs (<span className="num">{legs.length}</span>)
        </span>
        <button
          type="button"
          onClick={handleAddLeg}
          disabled={expirations.length === 0}
          className="glass-btn !h-6 !px-2.5 text-[11px]"
        >
          <Plus className="h-3 w-3" />
          <span>Add leg</span>
        </button>
      </div>

      <div className="flex-1 space-y-1.5 overflow-y-auto pr-0.5">
        {legs.map((leg) => {
          const expObj = expirations.find((e) => e.expiration === leg.expiration);
          const strikes = expObj
            ? Array.from(
                new Set(
                  expObj.contracts
                    .filter((c) => c.option_type === leg.option_type)
                    .map((c) => c.strike)
                )
              ).sort((a, b) => a - b)
            : [leg.strike];

          return (
            <div
              key={leg.uid}
              className="glass-card flex items-center justify-between gap-2 px-2.5 py-1.5"
            >
              <input
                type="checkbox"
                checked={leg.enabled}
                onChange={(e) => updateLeg(leg.uid, { enabled: e.target.checked })}
                aria-label="Enable leg"
                className="h-3.5 w-3.5 accent-[#2EE59D]"
              />

              <select
                value={leg.qty}
                onChange={(e) => updateLeg(leg.uid, { qty: Number(e.target.value) })}
                aria-label="Quantity"
                className={`num h-6 rounded border border-white/10 bg-white/5 px-1 text-[11.5px] font-semibold ${
                  leg.qty > 0 ? 'text-[#2EE59D]' : 'text-[#FF5D6C]'
                }`}
              >
                {[-3, -2, -1, 1, 2, 3].map((q) => (
                  <option key={q} value={q} className="bg-[#121419]">
                    {q > 0 ? `+${q}` : q}
                  </option>
                ))}
              </select>

              <select
                value={leg.expiration}
                onChange={(e) => {
                  const nextExp = expirations.find((ex) => ex.expiration === e.target.value);
                  const match = nextExp?.contracts.find(
                    (c) => c.option_type === leg.option_type && c.strike === leg.strike
                  ) ?? nextExp?.contracts[0];
                  if (match) {
                    updateLeg(leg.uid, {
                      expiration: e.target.value,
                      strike: match.strike,
                      bid: match.bid,
                      ask: match.ask,
                      mid: match.mid,
                      entry_price: match.mid,
                      iv: match.iv,
                    });
                  } else {
                    updateLeg(leg.uid, { expiration: e.target.value });
                  }
                }}
                className="num h-6 rounded border border-white/10 bg-white/5 px-1.5 text-[11px] text-[#F2F4F8]"
              >
                {expirations.length > 0 ? (
                  expirations.map((ex) => (
                    <option key={ex.expiration} value={ex.expiration} className="bg-[#121419]">
                      {ex.expiration.slice(5)}
                    </option>
                  ))
                ) : (
                  <option value={leg.expiration} className="bg-[#121419]">
                    {leg.expiration.slice(5)}
                  </option>
                )}
              </select>

              <select
                value={leg.strike}
                onChange={(e) => {
                  const k = Number(e.target.value);
                  const match = expObj?.contracts.find(
                    (c) => c.option_type === leg.option_type && c.strike === k
                  );
                  updateLeg(leg.uid, {
                    strike: k,
                    ...(match
                      ? {
                          bid: match.bid,
                          ask: match.ask,
                          mid: match.mid,
                          entry_price: match.mid,
                          iv: match.iv,
                        }
                      : {}),
                  });
                }}
                className="num h-6 rounded border border-white/10 bg-white/5 px-1.5 text-[11.5px] text-[#F2F4F8]"
              >
                {strikes.map((k) => (
                  <option key={k} value={k} className="bg-[#121419]">
                    {k}
                  </option>
                ))}
              </select>

              <select
                value={leg.option_type}
                onChange={(e) => {
                  const ot = e.target.value as OptionType;
                  const match = expObj?.contracts.find(
                    (c) => c.option_type === ot && c.strike === leg.strike
                  );
                  updateLeg(leg.uid, {
                    option_type: ot,
                    ...(match
                      ? {
                          bid: match.bid,
                          ask: match.ask,
                          mid: match.mid,
                          entry_price: match.mid,
                          iv: match.iv,
                        }
                      : {}),
                  });
                }}
                className="h-6 rounded border border-white/10 bg-white/5 px-1 text-[11px] text-[#A1A9B8]"
              >
                <option value="C" className="bg-[#121419]">C</option>
                <option value="P" className="bg-[#121419]">P</option>
              </select>

              <label className="flex items-center gap-1 text-[11px] text-[#A1A9B8]">
                <span>@</span>
                <input
                  type="number"
                  step={0.05}
                  value={Number(leg.entry_price.toFixed(2))}
                  onChange={(e) =>
                    updateLeg(leg.uid, { entry_price: Math.max(0, Number(e.target.value)) })
                  }
                  className="num h-6 w-14 rounded border border-white/10 bg-white/5 px-1 text-right text-[#F2F4F8]"
                />
              </label>

              <div className="flex items-center gap-1.5">
                <input
                  type="range"
                  min={-0.1}
                  max={0.1}
                  step={0.001}
                  value={leg.iv_offset}
                  onChange={(e) =>
                    updateLeg(leg.uid, { iv_offset: parseFloat(e.target.value) })
                  }
                  className="w-16 accent-[#60B4FF]"
                  title="Per-leg 0.1% IV offset"
                />
                <span className="num w-11 text-right text-[10.5px] text-[#A1A9B8]">
                  {((leg.iv + leg.iv_offset) * 100).toFixed(1)}%
                </span>
              </div>

              <button
                type="button"
                onClick={() => onChangeLegs(legs.filter((l) => l.uid !== leg.uid))}
                aria-label="Remove leg"
                className="text-[#6E7687] hover:text-[#FF5D6C] cursor-pointer"
              >
                <Trash2 className="h-3.5 w-3.5" />
              </button>
            </div>
          );
        })}
      </div>
    </div>
  );
};
