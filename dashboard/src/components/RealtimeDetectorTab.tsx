import React from 'react'
import { TrendingUp, TrendingDown, ShieldAlert, CheckCircle2, Sparkles, Gauge } from 'lucide-react'
import type { PairSymbol, RealtimeSnapshot } from '../types'
import { RegimeGauge } from './RegimeGauge'

const PAIR_META: Record<
  PairSymbol,
  { name: PairSymbol; tag: string; subtitle: string; accent: string; borderAccent: string }
> = {
  PAXGUSDT: {
    name: 'PAXGUSDT',
    tag: 'Gold Hybrid',
    subtitle: 'Eff: Standalone LogReg 9f · Vol: Gold Cluster GBT (2021–26)',
    accent: 'text-amber-300',
    borderAccent: 'border-amber-500/30',
  },
  BTCUSDT: {
    name: 'BTCUSDT',
    tag: 'Perp Futures',
    subtitle: 'Eff: Futures RF 8f · Vol: Futures GBT 8f (Funding + OI)',
    accent: 'text-sky-300',
    borderAccent: 'border-sky-500/30',
  },
  ETHUSDT: {
    name: 'ETHUSDT',
    tag: 'Perp Futures',
    subtitle: 'Eff: DISABLED (OOS Noise) · Vol: Futures GBT 16f',
    accent: 'text-violet-300',
    borderAccent: 'border-violet-500/30',
  },
}

const SYMBOLS: PairSymbol[] = ['PAXGUSDT', 'BTCUSDT', 'ETHUSDT']

function regimeBadgeClass(regime: string): string {
  if (regime === 'Efficient' || regime === 'Tinggi') {
    return 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30'
  }
  if (regime === 'Inefficient' || regime === 'Rendah') {
    return 'bg-rose-500/15 text-rose-300 border-rose-500/30'
  }
  return 'bg-amber-500/15 text-amber-300 border-amber-500/30'
}

function fmtPrice(p: number | null | undefined): string {
  if (p == null) return '—'
  return Number(p).toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })
}

interface RealtimeDetectorTabProps {
  realtimeData: RealtimeSnapshot | null
  isLoading: boolean
}

export const RealtimeDetectorTab: React.FC<RealtimeDetectorTabProps> = ({ realtimeData, isLoading }) => {
  if (isLoading && !realtimeData) {
    return (
      <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-10 text-center space-y-2">
        <div className="inline-block w-7 h-7 border-2 border-sky-400 border-t-transparent rounded-full animate-spin" />
        <p className="text-sm text-slate-300">
          Menghubungkan ke Binance USD-M Futures &amp; menjalankan detektor real-time...
        </p>
      </div>
    )
  }

  if (!realtimeData || !realtimeData.pairs) {
    return (
      <div className="rounded-2xl border border-rose-500/30 bg-rose-950/20 p-6 text-sm text-rose-300">
        Backend real-time tidak terjangkau. Pastikan <code>scripts/serve_realtime.py</code> aktif di{' '}
        <code>http://127.0.0.1:8765</code>.
      </div>
    )
  }

  return (
    <div className="space-y-5">
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-4">
        {SYMBOLS.map((sym) => {
          const meta = PAIR_META[sym]
          const d = realtimeData.pairs[sym]
          if (!d) return null
          const tk = d.ticker
          const cs = d.current_session_live
          const ns = d.next_session_forecast
          const th = d.locked_252_thresholds
          const effDisabled = d.eff_status === 'DISABLED'
          const chgPos = tk.change_24h_pct >= 0
          const volMatch = Boolean(cs && cs.pre_open_forecast.volatility.predicted_class === cs.live_rv_regime)

          return (
            <div
              key={sym}
              className={`rounded-2xl border ${meta.borderAccent} bg-slate-900/80 p-4 sm:p-5 flex flex-col gap-4 shadow-lg`}
            >
              {/* Card Header + Live Market Ticker */}
              <div className="flex items-start justify-between gap-2 pb-3 border-b border-slate-800">
                <div className="min-w-0">
                  <div className="flex items-center gap-2">
                    <h2 className={`text-lg font-bold ${meta.accent}`}>{meta.name}</h2>
                    <span className="px-2 py-0.5 text-[11px] font-medium rounded-full bg-slate-800 text-slate-300 border border-slate-700">
                      {meta.tag}
                    </span>
                  </div>
                  <p className="text-[11px] text-slate-400 mt-0.5 truncate" title={meta.subtitle}>
                    {meta.subtitle}
                  </p>
                </div>

                <div className="text-right shrink-0">
                  <div className="text-lg font-bold font-mono tabular-nums text-white">
                    ${fmtPrice(tk.last_price)}
                  </div>
                  <div
                    className={`inline-flex items-center gap-1 text-xs font-mono tabular-nums ${
                      chgPos ? 'text-emerald-400' : 'text-rose-400'
                    }`}
                  >
                    {chgPos ? <TrendingUp className="w-3.5 h-3.5" /> : <TrendingDown className="w-3.5 h-3.5" />}
                    {chgPos ? '+' : ''}
                    {tk.change_24h_pct.toFixed(2)}%
                  </div>
                </div>
              </div>

              {/* Live Funding & OI Strip */}
              <div className="grid grid-cols-3 gap-2 text-[11px] font-mono">
                <div className="rounded-lg bg-slate-950/70 border border-slate-800/90 px-2.5 py-1.5">
                  <div className="text-slate-500 font-sans">Funding</div>
                  <div className={tk.live_funding_rate >= 0 ? 'text-emerald-400 font-semibold' : 'text-rose-400 font-semibold'}>
                    {(tk.live_funding_rate * 100).toFixed(4)}%
                  </div>
                </div>
                <div className="rounded-lg bg-slate-950/70 border border-slate-800/90 px-2.5 py-1.5">
                  <div className="text-slate-500 font-sans">Open Interest</div>
                  <div className="text-slate-200 font-semibold">
                    {Number(tk.live_open_interest).toLocaleString('en-US', { maximumFractionDigits: 0 })}
                  </div>
                </div>
                <div className="rounded-lg bg-slate-950/70 border border-slate-800/90 px-2.5 py-1.5">
                  <div className="text-slate-500 font-sans">24h Quote Vol</div>
                  <div className="text-slate-200 font-semibold">
                    ${(tk.quote_vol_24h_usd / 1e6).toFixed(1)}M
                  </div>
                </div>
              </div>

              {/* LIVE CURRENT SESSION INTRABAR DETECTOR */}
              <div className="rounded-xl bg-slate-950/80 border border-slate-800 p-3.5 space-y-3">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5 text-xs font-semibold text-white">
                    <Gauge className="w-3.5 h-3.5 text-emerald-400" />
                    <span>
                      LIVE CURRENT SESSION: {cs ? `${cs.session} (${cs.progress_pct}%)` : 'Dead Zone'}
                    </span>
                  </div>
                  {cs && <span className="text-[11px] font-mono text-slate-400">{cs.bars_elapsed_5m} bar 5m</span>}
                </div>

                {cs ? (
                  <>
                    <div className="grid grid-cols-2 gap-2.5 text-xs">
                      <div className="rounded-lg bg-slate-900 border border-slate-800 p-2.5 space-y-1.5">
                        <div className="flex items-center justify-between text-[11px] text-slate-400">
                          <span>Live Running ER</span>
                          <span className="font-mono text-slate-200">
                            {cs.live_er != null ? cs.live_er.toFixed(4) : '—'}
                          </span>
                        </div>
                        <div className="flex items-center justify-between">
                          <span className="text-[11px] text-slate-500">Aktual:</span>
                          <span className={`px-1.5 py-0.5 rounded border text-[11px] font-semibold ${regimeBadgeClass(cs.live_er_regime)}`}>
                            {cs.live_er_regime}
                          </span>
                        </div>
                        <div className="flex items-center justify-between text-[11px] pt-1 border-t border-slate-800/80">
                          <span className="text-slate-500">Pre-Open:</span>
                          <span className="font-mono text-slate-300">
                            {effDisabled
                              ? 'OFF'
                              : `${cs.pre_open_forecast.efficiency.predicted_class} (${cs.pre_open_forecast.efficiency.gauge_score_0_100})`}
                          </span>
                        </div>
                      </div>

                      <div className="rounded-lg bg-slate-900 border border-slate-800 p-2.5 space-y-1.5">
                        <div className="flex items-center justify-between text-[11px] text-slate-400">
                          <span>Live Running RV</span>
                          <span className="font-mono text-slate-200">
                            {cs.live_rv != null ? `${(cs.live_rv * 100).toFixed(3)}%` : '—'}
                          </span>
                        </div>
                        <div className="flex items-center justify-between">
                          <span className="text-[11px] text-slate-500">Aktual:</span>
                          <span className={`px-1.5 py-0.5 rounded border text-[11px] font-semibold ${regimeBadgeClass(cs.live_rv_regime)}`}>
                            {cs.live_rv_regime}
                          </span>
                        </div>
                        <div className="flex items-center justify-between text-[11px] pt-1 border-t border-slate-800/80">
                          <span className="text-slate-500">Pre-Open:</span>
                          <span className="font-mono text-slate-300 inline-flex items-center gap-1">
                            {cs.pre_open_forecast.volatility.predicted_class} ({cs.pre_open_forecast.volatility.gauge_score_0_100})
                            {volMatch && <CheckCircle2 className="w-3 h-3 text-emerald-400" />}
                          </span>
                        </div>
                      </div>
                    </div>

                    <div className="grid grid-cols-4 gap-1.5 text-[11px] font-mono text-center">
                      <div className="rounded bg-slate-900/80 py-1 px-1.5">
                        <div className="text-[10px] text-slate-500 font-sans">Sess Ret</div>
                        <div className={cs.session_return_pct >= 0 ? 'text-emerald-400' : 'text-rose-400'}>
                          {cs.session_return_pct >= 0 ? '+' : ''}
                          {cs.session_return_pct.toFixed(2)}%
                        </div>
                      </div>
                      <div className="rounded bg-slate-900/80 py-1 px-1.5">
                        <div className="text-[10px] text-slate-500 font-sans">Range</div>
                        <div className="text-slate-200">{cs.live_range_pct.toFixed(2)}%</div>
                      </div>
                      <div className="rounded bg-slate-900/80 py-1 px-1.5">
                        <div className="text-[10px] text-slate-500 font-sans">Hurst</div>
                        <div className="text-slate-200">{cs.live_hurst ?? '—'}</div>
                      </div>
                      <div className="rounded bg-slate-900/80 py-1 px-1.5">
                        <div className="text-[10px] text-slate-500 font-sans">Entropy</div>
                        <div className="text-slate-200">{cs.live_entropy ?? '—'}</div>
                      </div>
                    </div>
                  </>
                ) : (
                  <div className="text-xs text-slate-400 py-2">
                    Pasar di Dead Zone (21:00–00:00 UTC). Pantau forecast pre-open untuk sesi Asia di bawah.
                  </div>
                )}
              </div>

              {/* NEXT UPCOMING SESSION LIVE MODEL FORECAST */}
              <div className="space-y-2.5">
                <div className="flex items-center justify-between gap-2 text-xs">
                  <span className="inline-flex items-center gap-1.5 font-semibold text-white">
                    <Sparkles className="w-3.5 h-3.5 text-amber-400" />
                    NEXT FORECAST: {ns.session} ({ns.target_open_utc.slice(11, 16)} UTC)
                  </span>
                  <span
                    className={`px-2 py-0.5 rounded-full text-[10px] font-mono font-semibold ${
                      ns.lock_status === 'READY_PRE_OPEN_LOCK'
                        ? 'bg-emerald-500/15 text-emerald-300'
                        : 'bg-sky-500/15 text-sky-300'
                    }`}
                  >
                    Obs {ns.obs_completeness_pct}% ({ns.obs_bars}/{ns.expected_obs_bars})
                  </span>
                </div>

                <div className="grid grid-cols-2 gap-2.5">
                  <RegimeGauge
                    title="Model A: Efficiency"
                    score={ns.efficiency.gauge_score_0_100}
                    predictedClass={ns.efficiency.predicted_class}
                    probabilities={ns.efficiency.probabilities}
                    labels={['Inefficient', 'Neutral', 'Efficient']}
                    disabled={effDisabled}
                  />
                  <RegimeGauge
                    title="Model B: Volatility"
                    score={ns.volatility.gauge_score_0_100}
                    predictedClass={ns.volatility.predicted_class}
                    probabilities={ns.volatility.probabilities}
                    labels={['Rendah', 'Sedang', 'Tinggi']}
                    disabled={false}
                  />
                </div>

                {effDisabled && (
                  <div className="flex items-center gap-1.5 text-[11px] text-amber-300/90 bg-amber-500/10 border border-amber-500/20 rounded-lg px-2.5 py-1.5">
                    <ShieldAlert className="w-3.5 h-3.5 shrink-0" />
                    <span>ETH Efficiency dinonaktifkan (OOS &rho; +0.005 = noise). Gunakan Model B Volatility saja.</span>
                  </div>
                )}
              </div>

              {/* Locked 252-Session Thresholds */}
              <div className="mt-auto pt-2.5 border-t border-slate-800 flex items-center justify-between text-[11px] font-mono text-slate-400">
                <span>
                  ER p33/p67: {th.er_p33.toFixed(3)} / {th.er_p67.toFixed(3)}
                </span>
                <span>
                  RV p33/p67: {(th.rv_p33 * 100).toFixed(3)}% / {(th.rv_p67 * 100).toFixed(3)}%
                </span>
              </div>
            </div>
          )
        })}
      </div>

      <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4 text-xs text-slate-300">
        <strong className="text-white">Cara Baca Real-Time Detector:</strong>{' '}
        <span className="text-slate-400">
          <strong>Live Current Session</strong> membandingkan realisasi intrabar ER &amp; RV saat ini melawan threshold 252-sesi yang terkunci + memvalidasi prediksi Pre-Open sesi berjalan.{' '}
          <strong>Next Forecast</strong> terus memperbarui prediksi model untuk sesi berikutnya berdasarkan jendela observasi berjalan hingga tepat sebelum jam open (aturan integritas Telonics &sect;8/&sect;13).
        </span>
      </div>
    </div>
  )
}
