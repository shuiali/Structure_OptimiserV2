import React from 'react';
import type { SolverRules } from '../types/terminal';

interface SolverRulesPopoverProps {
  rules: SolverRules;
  maxBpr: number | null;
  onChangeRules: (next: SolverRules) => void;
  onChangeMaxBpr: (next: number | null) => void;
  onClose: () => void;
}

export const SolverRulesPopover: React.FC<SolverRulesPopoverProps> = ({
  rules,
  maxBpr,
  onChangeRules,
  onChangeMaxBpr,
  onClose,
}) => {
  return (
    <div
      className="glass-elevated absolute right-0 top-[calc(100%+10px)] z-50 w-[340px] p-4 text-[12.5px] text-[#F2F4F8]"
      role="dialog"
      aria-label="Solver rules"
    >
      <div className="mb-3 flex items-center justify-between">
        <span className="font-semibold text-[#F2F4F8]">Solver rules</span>
        <button
          type="button"
          onClick={onClose}
          className="text-[11.5px] text-[#A1A9B8] hover:text-[#F2F4F8] cursor-pointer"
        >
          Done
        </button>
      </div>

      <div className="space-y-3.5">
        {/* 1. Plateau half-width slider */}
        <div>
          <div className="mb-1 flex items-center justify-between">
            <label htmlFor="plateau-sd-slider" className="text-[#A1A9B8]">
              Plateau half-width
            </label>
            <span className="num font-medium text-[#F2F4F8]">
              ±{rules.plateau_sd.toFixed(1)}σ
            </span>
          </div>
          <input
            id="plateau-sd-slider"
            type="range"
            min={1.0}
            max={2.2}
            step={0.1}
            value={rules.plateau_sd}
            onChange={(e) =>
              onChangeRules({ ...rules, plateau_sd: parseFloat(e.target.value) })
            }
            className="w-full accent-[#2EE59D]"
          />
          <p className="mt-0.5 text-[11px] text-[#6E7687]">
            Hard limit; target 2.0σ
          </p>
        </div>

        {/* 1b. RV / IV ratio slider */}
        <div>
          <div className="mb-1 flex items-center justify-between">
            <label htmlFor="rv-iv-ratio-slider" className="text-[#A1A9B8]">
              RV / IV ratio
            </label>
            <span className="num font-medium text-[#F2F4F8]">
              {(rules.rv_iv_ratio ?? 0.85).toFixed(2)}
            </span>
          </div>
          <input
            id="rv-iv-ratio-slider"
            type="range"
            min={0.65}
            max={1.25}
            step={0.05}
            value={rules.rv_iv_ratio ?? 0.85}
            onChange={(e) =>
              onChangeRules({ ...rules, rv_iv_ratio: parseFloat(e.target.value) })
            }
            className="w-full accent-[#2EE59D]"
          />
          <p className="mt-0.5 text-[11px] text-[#6E7687]">
            0.85 = empirical VRP; 1.00 = risk-neutral
          </p>
        </div>

        {/* 2. Max BPR input */}
        <div>
          <div className="mb-1 flex items-center justify-between">
            <label htmlFor="max-bpr-input" className="text-[#A1A9B8]">
              Max BPR (USD, optional)
            </label>
            {maxBpr !== null && (
              <button
                type="button"
                onClick={() => onChangeMaxBpr(null)}
                className="text-[11px] text-[#60B4FF] hover:underline cursor-pointer"
              >
                Clear
              </button>
            )}
          </div>
          <input
            id="max-bpr-input"
            type="number"
            min={250}
            step={250}
            placeholder="No cap (uses $60,000 ceiling)"
            value={maxBpr ?? ''}
            onChange={(e) => {
              const raw = e.target.value.trim();
              if (!raw) {
                onChangeMaxBpr(null);
              } else {
                const parsed = Number(raw);
                if (Number.isFinite(parsed) && parsed > 0) onChangeMaxBpr(parsed);
              }
            }}
            className="num w-full rounded-lg border border-white/10 bg-white/5 px-2.5 py-1.5 text-[12.5px] text-[#F2F4F8] placeholder:text-[#6E7687]"
          />
        </div>

        {/* 3. Toggle 1: Minimum return on BPR */}
        <div className="rounded-xl border border-white/8 bg-white/[0.03] p-2.5">
          <label className="flex items-center justify-between gap-2 cursor-pointer">
            <span className="font-medium text-[#F2F4F8]">Minimum return on BPR</span>
            <input
              type="checkbox"
              checked={rules.velocity_on}
              onChange={(e) =>
                onChangeRules({ ...rules, velocity_on: e.target.checked })
              }
              className="h-4 w-4 accent-[#2EE59D]"
            />
          </label>
          <p className="mt-1 text-[11px] text-[#A1A9B8]">
            Require at least {Math.round(rules.rho_min * 100)}% total return or{' '}
            {(rules.theta_min * 100).toFixed(2)}%/day of BPR.
          </p>
          {rules.velocity_on && (
            <div className="mt-2 grid grid-cols-2 gap-2">
              <label className="text-[11px] text-[#A1A9B8]">
                Min %
                <input
                  type="number"
                  step={1}
                  min={1}
                  max={100}
                  value={Math.round(rules.rho_min * 100)}
                  onChange={(e) =>
                    onChangeRules({
                      ...rules,
                      rho_min: Math.max(0.01, Number(e.target.value) / 100),
                    })
                  }
                  className="num mt-0.5 w-full rounded border border-white/10 bg-white/5 px-2 py-1 text-[#F2F4F8]"
                />
              </label>
              <label className="text-[11px] text-[#A1A9B8]">
                Min %/day
                <input
                  type="number"
                  step={0.05}
                  min={0.05}
                  max={5}
                  value={Number((rules.theta_min * 100).toFixed(2))}
                  onChange={(e) =>
                    onChangeRules({
                      ...rules,
                      theta_min: Math.max(0.0005, Number(e.target.value) / 100),
                    })
                  }
                  className="num mt-0.5 w-full rounded border border-white/10 bg-white/5 px-2 py-1 text-[#F2F4F8]"
                />
              </label>
            </div>
          )}
        </div>

        {/* 4. Toggle 2: Short front theta */}
        <div className="rounded-xl border border-white/8 bg-white/[0.03] p-2.5">
          <label className="flex items-center justify-between gap-2 cursor-pointer">
            <span className="font-medium text-[#F2F4F8]">Short front theta</span>
            <input
              type="checkbox"
              checked={rules.short_front_theta}
              onChange={(e) =>
                onChangeRules({ ...rules, short_front_theta: e.target.checked })
              }
              className="h-4 w-4 accent-[#2EE59D]"
            />
          </label>
          <p className="mt-1 text-[11px] text-[#A1A9B8]">
            Require net short contracts in the front expiration to harvest near-term decay.
          </p>
        </div>

        {/* 5. Allow rule relaxation */}
        <label className="flex items-center justify-between gap-2 rounded-xl border border-white/8 bg-white/[0.03] p-2.5 cursor-pointer">
          <span className="text-[#F2F4F8]">
            Allow rule relaxation when nothing qualifies
          </span>
          <input
            type="checkbox"
            checked={rules.allow_relaxation}
            onChange={(e) =>
              onChangeRules({ ...rules, allow_relaxation: e.target.checked })
            }
            className="h-4 w-4 accent-[#2EE59D]"
          />
        </label>
      </div>
    </div>
  );
};
