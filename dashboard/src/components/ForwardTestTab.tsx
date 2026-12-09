import React, { useEffect, useState } from 'react'
import { Database, RefreshCw, CheckCircle2, XCircle, Clock } from 'lucide-react'

interface SummaryRow {
  symbol: string
  n_settled: number
  first_session_utc: string | null
  last_session_utc: string | null
  eff_acc: number | null
  persist_eff_acc: number | null
  vol_acc: number | null
  persist_vol_acc: number | null
}

interface RecentRow {
  symbol: string
  session_name: string
  target_open_utc: string
  decision_time_utc: string
  forecast_status: string
  eff_active: boolean
  eff_pred_class: string
  eff_gauge_score: number
  actual_eff_class: string | null
  actual_er: number | null
  eff_hit: boolean | null
  vol_pred_class: string
  vol_gauge_score: number
  actual_vol_class: string | null
  actual_rv: number | null
  vol_hit: boolean | null
  session_return_pct: number | null
}

interface ForwardTestPayload {
  db_connected: boolean
  reason?: string
  summary?: SummaryRow[]
  recent?: RecentRow[]
}

export const ForwardTestTab: React.FC = () => {
  const [data, setData] = useState<ForwardTestPayload | null>(null)
  const [loading, setLoading] = useState<boolean>(false)

  const load = async () => {
    setLoading(true)
    try {
      const r = await fetch('/api/forward-test')
      const j: ForwardTestPayload = await r.json()
      setData(j)
    } catch {
      setData({ db_connected: false, reason: 'Failed to reach /api/forward-test' })
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    load()
  }, [])

  return (
    <div className="space-y-5">
      <div className="rounded-2xl border border-slate-800 bg-slate-900/75 p-4 sm:p-5 flex flex-wrap items-center justify-between gap-3">
        <div className="space-y-1">
          <div className="flex items-center gap-2">
            <Database className="w-4 h-4 text-sky-400" />
            <h2 className="text-base font-bold text-white">Live Forward-Test Tracker — PostgreSQL (PRD &sect;14.8)</h2>
          </div>
          <p className="text-xs text-slate-400">
            Mencatat prediksi pre-open (<code>regime_predictions</code>) vs hasil aktual sesi tutup (<code>session_actuals</code>) selama 2–4 minggu
          </p>
        </div>
        <button
          onClick={load}
          disabled={loading}
          className="px-3 py-1.5 rounded-lg text-xs font-medium border border-sky-500/40 bg-sky-500/15 text-sky-300 hover:bg-sky-500/25 transition inline-flex items-center gap-1.5 cursor-pointer"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
          Refresh DB
        </button>
      </div>

      {!data?.db_connected ? (
        <div className="rounded-2xl border border-amber-500/30 bg-amber-950/20 p-5 space-y-3 text-xs text-slate-300">
          <div className="font-semibold text-amber-300 text-sm">PostgreSQL Belum Terhubung ({data?.reason || 'Menunggu .env'})</div>
          <p>Skema database (<code>db/schema.sql</code>) dan worker otomatis (<code>scripts/forward_test_worker.py</code>) sudah siap. Aktifkan dengan 3 langkah:</p>
          <pre className="p-3 rounded-lg bg-slate-950 border border-slate-800 font-mono text-[11px] overflow-x-auto text-slate-200">{`1. Buat database:
   /Library/PostgreSQL/18/bin/createdb -h 127.0.0.1 -U postgres regime_detector

2. Copy .env.example -> .env dan isi password Postgres Anda:
   DATABASE_URL=postgresql://postgres:PASSWORD_ANDA@127.0.0.1:5432/regime_detector

3. Inisialisasi tabel & jalankan worker forward-test:
   PYTHONPATH=. .venv/bin/python scripts/forward_test_worker.py --init-db --log-pre-open
   PYTHONPATH=. .venv/bin/python scripts/forward_test_worker.py --loop`}</pre>
        </div>
      ) : (
        <>
          {/* Summary Scoreboard */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            {(data.summary && data.summary.length > 0 ? data.summary : []).map((row) => (
              <div key={row.symbol} className="rounded-xl border border-slate-800 bg-slate-900/75 p-4 space-y-2 text-xs">
                <div className="flex items-center justify-between">
                  <span className="text-sm font-bold text-white">{row.symbol}</span>
                  <span className="font-mono text-slate-400">{row.n_settled} sesi settled</span>
                </div>
                <div className="grid grid-cols-2 gap-2 font-mono">
                  <div className="rounded bg-slate-950 p-2 border border-slate-800">
                    <div className="text-slate-500 font-sans">Eff Acc (vs Base)</div>
                    <div className="text-sm font-bold text-sky-300">
                      {row.eff_acc != null ? `${(row.eff_acc * 100).toFixed(1)}%` : '—'}
                    </div>
                    <div className="text-[11px] text-slate-500">
                      Base: {row.persist_eff_acc != null ? `${(row.persist_eff_acc * 100).toFixed(1)}%` : '—'}
                    </div>
                  </div>
                  <div className="rounded bg-slate-950 p-2 border border-slate-800">
                    <div className="text-slate-500 font-sans">Vol Acc (vs Base)</div>
                    <div className="text-sm font-bold text-emerald-400">
                      {row.vol_acc != null ? `${(row.vol_acc * 100).toFixed(1)}%` : '—'}
                    </div>
                    <div className="text-[11px] text-slate-500">
                      Base: {row.persist_vol_acc != null ? `${(row.persist_vol_acc * 100).toFixed(1)}%` : '—'}
                    </div>
                  </div>
                </div>
              </div>
            ))}
          </div>

          {/* Recent Predictions vs Actuals Table */}
          <div className="rounded-2xl border border-slate-800 bg-slate-900/75 p-4 space-y-3">
            <h3 className="text-sm font-semibold text-white">Riwayat Prediksi Pre-Open vs Realisasi Market</h3>
            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left border-collapse min-w-[760px]">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400">
                    <th className="py-2 pr-3">Open UTC</th>
                    <th className="py-2 px-2">Pair / Sesi</th>
                    <th className="py-2 px-2">Status</th>
                    <th className="py-2 px-2">Eff Pred &rarr; Actual</th>
                    <th className="py-2 px-2">Vol Pred &rarr; Actual</th>
                    <th className="py-2 pl-2 text-right">Return %</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/80 font-mono">
                  {(data.recent || []).map((r, i) => (
                    <tr key={i} className="hover:bg-slate-800/30">
                      <td className="py-2 pr-3 text-slate-300">{r.target_open_utc.slice(0, 16).replace('T', ' ')}</td>
                      <td className="py-2 px-2 font-sans">
                        <strong className="text-white">{r.symbol}</strong>{' '}
                        <span className="text-slate-400">{r.session_name}</span>
                      </td>
                      <td className="py-2 px-2 text-[11px]">
                        {r.actual_vol_class ? (
                          <span className="text-emerald-400">SETTLED</span>
                        ) : (
                          <span className="inline-flex items-center gap-1 text-amber-300">
                            <Clock className="w-3 h-3" /> PENDING
                          </span>
                        )}
                      </td>
                      <td className="py-2 px-2">
                        {r.eff_active ? (
                          <span className="inline-flex items-center gap-1.5">
                            {r.eff_pred_class} ({r.eff_gauge_score.toFixed(0)}) &rarr; {r.actual_eff_class || '…'}
                            {r.eff_hit === true && <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />}
                            {r.eff_hit === false && <XCircle className="w-3.5 h-3.5 text-rose-400" />}
                          </span>
                        ) : (
                          <span className="text-slate-500">DISABLED</span>
                        )}
                      </td>
                      <td className="py-2 px-2">
                        <span className="inline-flex items-center gap-1.5">
                          {r.vol_pred_class} ({r.vol_gauge_score.toFixed(0)}) &rarr; {r.actual_vol_class || '…'}
                          {r.vol_hit === true && <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />}
                          {r.vol_hit === false && <XCircle className="w-3.5 h-3.5 text-rose-400" />}
                        </span>
                      </td>
                      <td className="py-2 pl-2 text-right">
                        {r.session_return_pct != null ? `${r.session_return_pct >= 0 ? '+' : ''}${r.session_return_pct.toFixed(2)}%` : '—'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  )
}
