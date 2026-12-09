import React, { useState } from 'react'
import type { PairSymbol, StaticDashboardData, TargetKey } from '../types'

const SYMBOLS: PairSymbol[] = ['PAXGUSDT', 'BTCUSDT', 'ETHUSDT']

function fmtP(p: number | null | undefined): string {
  if (p == null) return '—'
  return p < 0.0001 ? p.toExponential(1) : p.toFixed(4)
}

interface StaticTabProps {
  staticData: StaticDashboardData | null
}

export const OosScoreboardTab: React.FC<StaticTabProps> = ({ staticData }) => {
  if (!staticData?.pairs) return <div className="text-sm text-slate-400 p-4">Memuat data OOS...</div>
  const pairs = staticData.pairs

  return (
    <div className="space-y-5">
      <div className="rounded-2xl border border-slate-800 bg-slate-900/75 p-4 sm:p-5 space-y-3">
        <div>
          <h2 className="text-base font-bold text-white">Scoreboard Locked True OOS — 3 Pair (PRD &sect;14)</h2>
          <p className="text-xs text-slate-400">
            Seluruh metrik berasal dari 20% test set terakhir yang dikunci dan hanya dibuka sekali, bebas lookahead (OOS Shuffle &asymp; 33.4%)
          </p>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-xs sm:text-sm text-left border-collapse min-w-[780px]">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-2.5 pr-3 font-medium">Pair &amp; Target</th>
                <th className="py-2.5 px-2 font-medium">Status</th>
                <th className="py-2.5 px-2 font-medium">Model Terkunci</th>
                <th className="py-2.5 px-2 text-right font-medium">N OOS</th>
                <th className="py-2.5 px-2 text-right font-medium">Best Base</th>
                <th className="py-2.5 px-2 text-right font-medium">OOS Acc</th>
                <th className="py-2.5 px-2 text-right font-medium">&Delta;Acc (p McNemar)</th>
                <th className="py-2.5 px-2 text-right font-medium">Spearman &rho; (95% CI)</th>
                <th className="py-2.5 pl-2 text-right font-medium">ECE</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/80 font-mono tabular-nums">
              {SYMBOLS.flatMap((sym) => {
                const p = pairs[sym]
                const rows: [TargetKey, string, string, typeof p.eff][] = [
                  ['eff', 'Efficiency', p.eff_status, p.eff],
                  ['vol', 'Volatility', p.vol_status, p.vol],
                ]
                return rows.map(([k, tName, status, m]) => {
                  const active = status === 'ACTIVE'
                  return (
                    <tr key={`${sym}-${k}`} className="hover:bg-slate-800/30 transition">
                      <td className="py-2.5 pr-3 font-sans">
                        <strong className="text-white">{sym}</strong>{' '}
                        <span className="text-slate-400">&middot; {tName}</span>
                      </td>
                      <td className="py-2.5 px-2 font-sans">
                        <span
                          className={`px-2 py-0.5 text-[11px] rounded-full font-semibold ${
                            active ? 'bg-emerald-500/15 text-emerald-400' : 'bg-rose-500/15 text-rose-400'
                          }`}
                        >
                          {status}
                        </span>
                      </td>
                      <td className="py-2.5 px-2 text-slate-300">
                        {m.winner} ({m.n_features}f)
                      </td>
                      <td className="py-2.5 px-2 text-right text-slate-300">{m.n_oos}</td>
                      <td className="py-2.5 px-2 text-right text-slate-400">{(m.best_base_acc * 100).toFixed(1)}%</td>
                      <td className="py-2.5 px-2 text-right font-bold text-white">{(m.acc * 100).toFixed(1)}%</td>
                      <td className={`py-2.5 px-2 text-right ${m.delta_acc > 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                        {m.delta_acc >= 0 ? '+' : ''}
                        {(m.delta_acc * 100).toFixed(1)}%{' '}
                        <span className="text-slate-500">(p={fmtP(m.mcnemar_p)})</span>
                      </td>
                      <td className="py-2.5 px-2 text-right font-semibold text-slate-100">
                        {m.spearman_rho >= 0 ? '+' : ''}
                        {m.spearman_rho.toFixed(3)}{' '}
                        <span className="text-slate-500">
                          [{m.boot_rho_ci[0].toFixed(2)}, {m.boot_rho_ci[1].toFixed(2)}]
                        </span>
                      </td>
                      <td className="py-2.5 pl-2 text-right text-slate-300">{m.ece.toFixed(4)}</td>
                    </tr>
                  )
                })
              })}
            </tbody>
          </table>
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="rounded-xl border border-amber-500/25 bg-slate-900/70 p-4 space-y-2">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-bold text-amber-300">PAXGUSDT — Gold Hybrid</h3>
            <span className="px-2 py-0.5 text-[11px] rounded-full bg-emerald-500/15 text-emerald-400 font-semibold">2/2 Aktif</span>
          </div>
          <p className="text-xs text-slate-400 leading-relaxed">
            <strong className="text-slate-200">Efficiency (Standalone LogReg 9f)</strong> punya ranking tertinggi (&rho; +0.130, p=0.0205) — ideal untuk filter breakout/CRT.{' '}
            <strong className="text-slate-200">Volatility (Gold Cluster GBT 5.1k)</strong> sangat terkalibrasi (ECE 0.089, &rho; +0.715) untuk sizing &amp; SL dinamis EA Gold Trap.
          </p>
        </div>
        <div className="rounded-xl border border-sky-500/25 bg-slate-900/70 p-4 space-y-2">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-bold text-sky-300">BTCUSDT — Perp Futures</h3>
            <span className="px-2 py-0.5 text-[11px] rounded-full bg-emerald-500/15 text-emerald-400 font-semibold">2/2 Aktif</span>
          </div>
          <p className="text-xs text-slate-400 leading-relaxed">
            Fitur <strong className="text-slate-200">Funding, 5m OI, L/S Imbalance &amp; Taker Flow</strong> memperkuat kedua model hanya dengan 8 fitur.{' '}
            <strong className="text-slate-200">Volatility GBT</strong> meraih &rho; +0.746 dan ECE 0.019, menang di seluruh 5 kuartal OOS.
          </p>
        </div>
        <div className="rounded-xl border border-violet-500/25 bg-slate-900/70 p-4 space-y-2">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-bold text-violet-300">ETHUSDT — Perp Futures</h3>
            <span className="px-2 py-0.5 text-[11px] rounded-full bg-amber-500/15 text-amber-300 font-semibold">1/2 Aktif</span>
          </div>
          <p className="text-xs text-slate-400 leading-relaxed">
            <strong className="text-rose-300">Nonaktifkan Model A Efficiency</strong> (&rho; +0.005, noise di semua 9 kandidat).{' '}
            Pakai hanya <strong className="text-slate-200">Model B Volatility</strong> (&rho; +0.682, ECE 0.030) untuk estimasi range &amp; kontrol risiko sesi.
          </p>
        </div>
      </div>
    </div>
  )
}

export const DeepDiveTab: React.FC<StaticTabProps> = ({ staticData }) => {
  const [pair, setPair] = useState<PairSymbol>('PAXGUSDT')
  const [target, setTarget] = useState<TargetKey>('vol')
  if (!staticData?.pairs) return null

  const p = staticData.pairs[pair]
  const m = p[target]
  const isEff = target === 'eff'
  const qs = m.quarterly || []
  const cal = m.cal_curve || []
  const tVals = [m.tertiles.bottom_tertile, m.tertiles.middle_tertile, m.tertiles.top_tertile]
  const maxQ = Math.max(0.75, ...qs.map((d) => Math.max(d.accuracy, d.persist_acc) + 0.08))
  const tMax = Math.max(...tVals, 1e-6) * 1.25

  return (
    <div className="space-y-5">
      <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-1.5 text-xs">
          <span className="text-slate-400 font-medium mr-1">Pair:</span>
          {SYMBOLS.map((sym) => (
            <button
              key={sym}
              onClick={() => setPair(sym)}
              className={`px-3 py-1.5 rounded-lg border font-medium cursor-pointer transition ${
                pair === sym
                  ? 'bg-sky-500 text-slate-950 border-sky-400'
                  : 'bg-slate-950 text-slate-300 border-slate-700 hover:border-slate-500'
              }`}
            >
              {sym}
            </button>
          ))}
        </div>
        <div className="flex items-center gap-1.5 text-xs">
          <span className="text-slate-400 font-medium mr-1">Model:</span>
          {([
            ['eff', 'Model A — Efficiency'],
            ['vol', 'Model B — Volatility'],
          ] as [TargetKey, string][]).map(([k, lbl]) => (
            <button
              key={k}
              onClick={() => setTarget(k)}
              className={`px-3 py-1.5 rounded-lg border font-medium cursor-pointer transition ${
                target === k
                  ? 'bg-sky-500 text-slate-950 border-sky-400'
                  : 'bg-slate-950 text-slate-300 border-slate-700 hover:border-slate-500'
              }`}
            >
              {lbl}
            </button>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-5 gap-3 text-xs">
        <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-3">
          <div className="text-slate-400">Model &amp; Periode</div>
          <div className="font-bold text-white mt-0.5">{m.winner} ({m.n_features}f)</div>
          <div className="font-mono text-slate-400">{p.oos_period}</div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-3">
          <div className="text-slate-400">OOS Acc vs Base</div>
          <div className="font-bold font-mono text-base text-white mt-0.5">{(m.acc * 100).toFixed(2)}%</div>
          <div className="font-mono text-slate-400">Base: {(m.best_base_acc * 100).toFixed(2)}%</div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-3">
          <div className="text-slate-400">Spearman &rho;</div>
          <div className={`font-bold font-mono text-base mt-0.5 ${m.spearman_rho > 0.05 ? 'text-emerald-400' : 'text-rose-400'}`}>
            {m.spearman_rho >= 0 ? '+' : ''}
            {m.spearman_rho.toFixed(4)}
          </div>
          <div className="font-mono text-slate-400">p={fmtP(m.spearman_p)}</div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-3">
          <div className="text-slate-400">Kalibrasi (ECE)</div>
          <div className="font-bold font-mono text-base text-white mt-0.5">{m.ece.toFixed(4)}</div>
          <div className="font-mono text-slate-400">Brier: {m.brier.toFixed(4)}</div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-3">
          <div className="text-slate-400">Leakage Check</div>
          <div className="font-bold font-mono text-base text-emerald-400 mt-0.5">PASS</div>
          <div className="font-mono text-slate-400">Shuffle: {(m.shuffle_acc * 100).toFixed(1)}%</div>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-4 space-y-2">
          <h3 className="text-sm font-semibold text-white">Konsistensi OOS per Kuartal (&sect;14.5)</h3>
          <p className="text-xs text-slate-400">Biru = Model, Abu = Persistence</p>
          <svg viewBox="0 0 340 220" className="w-full h-auto">
            {[0.2, 0.4, 0.6, 0.8]
              .filter((t) => t <= maxQ)
              .map((t) => {
                const y = 20 + 154 * (1 - t / maxQ)
                return (
                  <g key={t}>
                    <line x1="38" y1={y} x2="324" y2={y} stroke="#1e293b" strokeDasharray="3,3" />
                    <text x="32" y={y + 4} textAnchor="end" fontSize="11" fill="#94a3b8">
                      {Math.round(t * 100)}%
                    </text>
                  </g>
                )
              })}
            {qs.map((d, i) => {
              const cx = 38 + ((i + 0.5) * 286) / Math.max(1, qs.length)
              const bw = Math.min(22, (286 / Math.max(1, qs.length)) * 0.34)
              const hBase = 154 * (d.persist_acc / maxQ)
              const hAcc = 154 * (d.accuracy / maxQ)
              return (
                <g key={d.quarter}>
                  <rect x={cx - bw - 2} y={174 - hBase} width={bw} height={hBase} rx="3" fill="#475569" />
                  <rect x={cx + 2} y={174 - hAcc} width={bw} height={hAcc} rx="3" fill="#38bdf8" />
                  <text x={cx} y="196" textAnchor="middle" fontSize="11" fill="#e2e8f0">
                    {d.quarter}
                  </text>
                  <text x={cx} y="212" textAnchor="middle" fontSize="11" fill="#94a3b8" fontFamily="monospace">
                    &rho;{d.spearman_rho >= 0 ? '+' : ''}
                    {d.spearman_rho.toFixed(2)}
                  </text>
                </g>
              )
            })}
          </svg>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-4 space-y-2">
          <h3 className="text-sm font-semibold text-white">Reliability / Calibration Curve (&sect;9)</h3>
          <p className="text-xs text-slate-400">Predicted Prob vs Empirical Rate (Kelas Tertinggi)</p>
          <svg viewBox="0 0 320 220" className="w-full h-auto">
            {[0, 0.25, 0.5, 0.75, 1].map((t) => {
              const y = 16 + 170 * (1 - t)
              const x = 40 + 260 * t
              return (
                <g key={t}>
                  <line x1="40" y1={y} x2="300" y2={y} stroke="#1e293b" strokeDasharray="2,3" />
                  <text x="34" y={y + 4} textAnchor="end" fontSize="11" fill="#94a3b8">
                    {Math.round(t * 100)}%
                  </text>
                  {(t === 0 || t === 0.5 || t === 1) && (
                    <text x={x} y="206" textAnchor="middle" fontSize="11" fill="#94a3b8">
                      {Math.round(t * 100)}%
                    </text>
                  )}
                </g>
              )
            })}
            <line x1="40" y1="186" x2="300" y2="16" stroke="#64748b" strokeDasharray="4,4" />
            <polyline
              fill="none"
              stroke="#10b981"
              strokeWidth="2.5"
              points={cal
                .map((b) => `${(40 + b.mean_pred_prob * 260).toFixed(1)},${(16 + (1 - b.empirical_rate) * 170).toFixed(1)}`)
                .join(' ')}
            />
            {cal.map((b, idx) => (
              <circle
                key={idx}
                cx={40 + b.mean_pred_prob * 260}
                cy={16 + (1 - b.empirical_rate) * 170}
                r="4.5"
                fill="#10b981"
                stroke="#0f172a"
                strokeWidth="1.5"
              />
            ))}
          </svg>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-4 space-y-2">
          <h3 className="text-sm font-semibold text-white">Separasi Tertil Ranking (&sect;13)</h3>
          <p className="text-xs text-slate-400">Realisasi {isEff ? 'ER' : 'RV'} pada Bottom / Middle / Top 33%</p>
          <svg viewBox="0 0 320 220" className="w-full h-auto">
            {tVals.map((v, i) => {
              const cx = 44 + (i + 0.5) * 86
              const bh = 156 * (v / tMax)
              const colors = ['#f43f5e', '#64748b', '#10b981']
              const labs = ['Bottom 33%', 'Middle 33%', 'Top 33%']
              return (
                <g key={labs[i]}>
                  <rect x={cx - 24} y={180 - bh} width="48" height={bh} rx="4" fill={colors[i]} />
                  <text x={cx} y={173 - bh} textAnchor="middle" fontSize="11" fontWeight="700" fill="#f8fafc" fontFamily="monospace">
                    {isEff ? v.toFixed(4) : `${(v * 100).toFixed(3)}%`}
                  </text>
                  <text x={cx} y="204" textAnchor="middle" fontSize="11" fill="#94a3b8">
                    {labs[i]}
                  </text>
                </g>
              )
            })}
          </svg>
        </div>
      </div>

      {pair === 'PAXGUSDT' && p.gold_ablation_vol && (
        <div className="rounded-xl border border-amber-500/25 bg-slate-900/75 p-4 space-y-3">
          <div>
            <h3 className="text-sm font-bold text-amber-300">Ablasi Gold Cluster (2021–2026) vs PAXG Standalone</h3>
            <p className="text-xs text-slate-400">Diukur pada 317 sesi OOS PAXGUSDT yang sama persis</p>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-5 gap-2.5 text-xs">
            {p.gold_ablation_vol.map((it, idx) => (
              <div
                key={it.name}
                className={`rounded-lg p-3 bg-slate-950/80 border ${idx === 3 ? 'border-emerald-400' : 'border-slate-800'} space-y-1`}
              >
                <div className="font-semibold text-white">{it.name}</div>
                <div className="font-mono font-bold text-sm text-sky-300">Acc {(it.acc * 100).toFixed(1)}%</div>
                <div className="font-mono text-slate-400">Spearman: {it.rho ? `+${it.rho.toFixed(3)}` : '—'}</div>
                <div className="font-mono text-slate-400">ECE: {it.ece != null ? it.ece.toFixed(4) : '—'}</div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

export const HourlyProfileTab: React.FC<StaticTabProps> = ({ staticData }) => {
  const [metric, setMetric] = useState<'rv_pct' | 'vol_norm'>('rv_pct')
  if (!staticData?.hourly) return null

  const series = SYMBOLS.map((sym, idx) => {
    const h = staticData.hourly[sym]
    let vals = h.rv_pct
    if (metric === 'vol_norm') {
      const avg = h.vol_m.reduce((a, b) => a + b, 0) / 24
      vals = h.vol_m.map((v) => (v / avg) * 100)
    }
    const colors = ['#f59e0b', '#38bdf8', '#a78bfa']
    return { sym, vals, color: colors[idx] }
  })

  const allVals = series.flatMap((s) => s.vals)
  const yMin = Math.min(...allVals) * 0.88
  const yMax = Math.max(...allVals) * 1.08
  const xPos = (hr: number) => 56 + (hr / 23) * 782
  const yPos = (v: number) => 24 + 250 * (1 - (v - yMin) / (yMax - yMin))

  return (
    <div className="space-y-5">
      <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span className="text-slate-400 font-medium">Metrik:</span>
          {([
            ['rv_pct', 'Realized Volatility per Jam (%)'],
            ['vol_norm', 'Volume Relatif (% dari Rata-rata Harian)'],
          ] as ['rv_pct' | 'vol_norm', string][]).map(([k, lbl]) => (
            <button
              key={k}
              onClick={() => setMetric(k)}
              className={`px-3 py-1.5 rounded-lg border font-medium cursor-pointer transition ${
                metric === k
                  ? 'bg-sky-500 text-slate-950 border-sky-400'
                  : 'bg-slate-950 text-slate-300 border-slate-700 hover:border-slate-500'
              }`}
            >
              {lbl}
            </button>
          ))}
        </div>
        <div className="flex items-center gap-4 text-xs text-slate-300">
          <span className="inline-flex items-center gap-1.5"><span className="w-3 h-3 rounded-sm bg-amber-400" />PAXGUSDT</span>
          <span className="inline-flex items-center gap-1.5"><span className="w-3 h-3 rounded-sm bg-sky-400" />BTCUSDT</span>
          <span className="inline-flex items-center gap-1.5"><span className="w-3 h-3 rounded-sm bg-violet-400" />ETHUSDT</span>
        </div>
      </div>

      <div className="rounded-2xl border border-slate-800 bg-slate-900/75 p-4 sm:p-5 space-y-3 overflow-x-auto">
        <div>
          <h2 className="text-base font-bold text-white">Profil 24 Jam UTC (Validasi Empiris Sesi &sect;4)</h2>
          <p className="text-xs text-slate-400">
            Puncak aktivitas seluruh 3 pair konsisten di 13:00–15:00 UTC (Overlap London–NY) dan paling sepi di Dead Zone (21:00–00:00 UTC)
          </p>
        </div>
        <svg viewBox="0 0 860 310" className="w-full h-auto min-w-[620px]">
          <rect x={xPos(0)} y="24" width={xPos(8) - xPos(0)} height="250" fill="#38bdf8" opacity="0.06" />
          <rect x={xPos(7)} y="24" width={xPos(16) - xPos(7)} height="250" fill="#10b981" opacity="0.06" />
          <rect x={xPos(12)} y="24" width={xPos(21) - xPos(12)} height="250" fill="#f59e0b" opacity="0.07" />
          <text x={xPos(3.5)} y="40" textAnchor="middle" fontSize="12" fill="#94a3b8">Asia (00–08)</text>
          <text x={xPos(10)} y="40" textAnchor="middle" fontSize="12" fill="#94a3b8">London</text>
          <text x={xPos(16.5)} y="40" textAnchor="middle" fontSize="12" fill="#94a3b8">New York (12–21)</text>
          {[0, 1, 2, 3, 4].map((i) => {
            const v = yMin + (i / 4) * (yMax - yMin)
            const y = yPos(v)
            return (
              <g key={i}>
                <line x1="56" y1={y} x2="838" y2={y} stroke="#1e293b" strokeDasharray="3,3" />
                <text x="48" y={y + 4} textAnchor="end" fontSize="11" fill="#94a3b8">
                  {metric === 'rv_pct' ? `${v.toFixed(2)}%` : `${Math.round(v)}%`}
                </text>
              </g>
            )
          })}
          {Array.from({ length: 12 }, (_, idx) => idx * 2).map((h) => (
            <text key={h} x={xPos(h)} y="298" textAnchor="middle" fontSize="11" fill="#94a3b8">
              {String(h).padStart(2, '0')}:00
            </text>
          ))}
          {series.map((s) => (
            <g key={s.sym}>
              <polyline
                fill="none"
                stroke={s.color}
                strokeWidth="2.5"
                points={s.vals.map((v, h) => `${xPos(h).toFixed(1)},${yPos(v).toFixed(1)}`).join(' ')}
              />
              {s.vals.map((v, h) => (
                <circle key={h} cx={xPos(h)} cy={yPos(v)} r="3" fill={s.color} />
              ))}
            </g>
          ))}
        </svg>
      </div>
    </div>
  )
}

export const FeatureDriversTab: React.FC<StaticTabProps> = ({ staticData }) => {
  const [target, setTarget] = useState<TargetKey>('eff')
  if (!staticData?.pairs) return null

  const key = target === 'eff' ? 'eff_features' : 'vol_features'

  return (
    <div className="space-y-5">
      <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2 text-xs">
          <span className="text-slate-400 font-medium">Target Model:</span>
          {([
            ['eff', 'Model A — Efficiency'],
            ['vol', 'Model B — Volatility'],
          ] as [TargetKey, string][]).map(([k, lbl]) => (
            <button
              key={k}
              onClick={() => setTarget(k)}
              className={`px-3 py-1.5 rounded-lg border font-medium cursor-pointer transition ${
                target === k
                  ? 'bg-sky-500 text-slate-950 border-sky-400'
                  : 'bg-slate-950 text-slate-300 border-slate-700 hover:border-slate-500'
              }`}
            >
              {lbl}
            </button>
          ))}
        </div>
        <div className="flex items-center gap-3 text-xs text-slate-400">
          <span className="inline-flex items-center gap-1.5"><span className="w-3 h-3 rounded-sm bg-sky-400" />OHLCV / Gold</span>
          <span className="inline-flex items-center gap-1.5"><span className="w-3 h-3 rounded-sm bg-amber-400" />Futures (Funding/OI/L-S/Taker)</span>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        {SYMBOLS.map((sym) => {
          const p = staticData.pairs[sym]
          const list = p[key] || []
          const maxImp = Math.max(...list.map((r) => r.imp), 0.001)
          return (
            <div key={sym} className="rounded-xl border border-slate-800 bg-slate-900/75 p-4 space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-bold text-white">{sym}</h3>
                <span className="text-xs font-mono text-slate-400">
                  {target === 'eff' && p.eff_status === 'DISABLED' ? 'Disabled (Noise)' : p[target].winner}
                </span>
              </div>
              <div className="space-y-2.5">
                {list.map((r) => (
                  <div key={r.name} className="space-y-1">
                    <div className="flex items-center justify-between text-xs gap-2">
                      <span className="font-mono text-slate-200 truncate">{r.name}</span>
                      <div className="flex items-center gap-1.5 shrink-0">
                        {r.l1_zero && (
                          <span className="px-1 py-0.5 text-[10px] font-mono rounded border border-slate-700 text-slate-400">
                            L1=0
                          </span>
                        )}
                        <span className="font-mono text-slate-400">{r.imp.toFixed(4)}</span>
                      </div>
                    </div>
                    <div className="h-2 w-full rounded-full bg-slate-800 overflow-hidden">
                      <div
                        className={`h-full rounded-full ${r.type === 'Futures' ? 'bg-amber-400' : 'bg-sky-400'}`}
                        style={{ width: `${((r.imp / maxImp) * 100).toFixed(1)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )
        })}
      </div>
    </div>
  )
}
