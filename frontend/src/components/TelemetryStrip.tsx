import React from 'react';
import type { PointEvaluation } from '../math/black76';
import { fmtSigned } from '../math/payoffHud';

interface TelemetryStripProps {
  bpr: number;
  netDebit: number;
  peakPnl: number;
  slippageUsd: number;
  slippagePct: number;
  plateauSd: { down: number; up: number } | null;
  pointEval: PointEvaluation;
}

export const TelemetryStrip: React.FC<TelemetryStripProps> = ({
  bpr,
  netDebit,
  peakPnl,
  slippageUsd,
  slippagePct,
  plateauSd,
  pointEval,
}) => {
  const rocPct = (peakPnl / Math.max(bpr, 1)) * 100;
  const minPlateau = plateauSd ? Math.min(plateauSd.down, plateauSd.up) : null;

  return (
    <div className="glass-panel flex flex-col justify-between p-3 text-[12px]">
      <div className="mb-2 flex items-center justify-between">
        <span className="font-semibold text-[#F2F4F8]">Telemetry</span>
        <span className="text-[11px] text-[#6E7687]">Live at scrubber</span>
      </div>

      {/* Tier 1 */}
      <div className="grid grid-cols-3 gap-2">
        <div className="rounded-xl border border-white/8 bg-white/[0.03] px-2.5 py-1.5">
          <div className="text-[10.5px] text-[#A1A9B8]">BPR</div>
          <div className="num font-semibold text-[#F2F4F8]">
            ${Math.round(bpr).toLocaleString('en-US')}
          </div>
        </div>
        <div className="rounded-xl border border-white/8 bg-white/[0.03] px-2.5 py-1.5">
          <div className="text-[10.5px] text-[#A1A9B8]">Net debit</div>
          <div className="num font-semibold text-[#F2F4F8]">
            {fmtSigned(netDebit, 0, '$', '')}
          </div>
        </div>
        <div className="rounded-xl border border-white/8 bg-white/[0.03] px-2.5 py-1.5">
          <div className="text-[10.5px] text-[#A1A9B8]">Peak P&amp;L</div>
          <div
            className={`num font-semibold ${
              peakPnl >= 0 ? 'text-[#2EE59D]' : 'text-[#FF5D6C]'
            }`}
          >
            {fmtSigned(peakPnl, 0, '$', '')}
          </div>
        </div>
        <div className="rounded-xl border border-white/8 bg-white/[0.03] px-2.5 py-1.5">
          <div className="text-[10.5px] text-[#A1A9B8]">Return on BPR</div>
          <div
            className={`num font-semibold ${
              rocPct >= 0 ? 'text-[#2EE59D]' : 'text-[#FF5D6C]'
            }`}
          >
            {fmtSigned(rocPct, 1, '', '%')}
          </div>
        </div>
        <div className="rounded-xl border border-white/8 bg-white/[0.03] px-2.5 py-1.5">
          <div className="text-[10.5px] text-[#A1A9B8]">Slippage drag</div>
          <div className="num text-[#F2B84B]">
            ${Math.round(slippageUsd)} ({slippagePct.toFixed(1)}%)
          </div>
        </div>
        <div className="rounded-xl border border-white/8 bg-white/[0.03] px-2.5 py-1.5">
          <div className="text-[10.5px] text-[#A1A9B8]">Plateau</div>
          <div className="num font-semibold text-[#F2B84B]">
            {minPlateau !== null ? `±${minPlateau.toFixed(1)}σ` : '—'}
          </div>
        </div>
      </div>

      {/* Tier 2: 7 Greeks */}
      <div className="mt-2 grid grid-cols-7 gap-1.5 border-t border-white/8 pt-2 text-center">
        <div>
          <div className="text-[10px] text-[#6E7687]">Δ</div>
          <div className="num text-[11px] text-[#F2F4F8]">{pointEval.delta.toFixed(1)}</div>
        </div>
        <div>
          <div className="text-[10px] text-[#6E7687]">Γ</div>
          <div className="num text-[11px] text-[#F2F4F8]">{pointEval.gamma.toFixed(2)}</div>
        </div>
        <div>
          <div className="text-[10px] text-[#6E7687]">Θ /td</div>
          <div className="num text-[11px] text-[#2EE59D]">
            {pointEval.theta_per_td.toFixed(1)}
          </div>
        </div>
        <div>
          <div className="text-[10px] text-[#6E7687]">ν</div>
          <div className="num text-[11px] text-[#F2F4F8]">{pointEval.vega.toFixed(1)}</div>
        </div>
        <div>
          <div className="text-[10px] text-[#6E7687]">W-ν</div>
          <div className="num text-[11px] text-[#F2F4F8]">
            {pointEval.weighted_vega.toFixed(1)}
          </div>
        </div>
        <div>
          <div className="text-[10px] text-[#6E7687]">Volga</div>
          <div className="num text-[11px] text-[#F2F4F8]">{pointEval.volga.toFixed(2)}</div>
        </div>
        <div>
          <div className="text-[10px] text-[#6E7687]">Vanna</div>
          <div className="num text-[11px] text-[#F2F4F8]">{pointEval.vanna.toFixed(2)}</div>
        </div>
      </div>
    </div>
  );
};
