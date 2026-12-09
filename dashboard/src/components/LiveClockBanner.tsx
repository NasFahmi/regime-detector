import React from 'react'
import { Clock, Activity, RefreshCw, Radio, Timer } from 'lucide-react'
import type { LiveClockState } from '../types'
import { formatHMS } from '../utils/sessionClock'

interface LiveClockBannerProps {
  clock: LiveClockState
  lastSyncedUtc?: string
  isRefreshing: boolean
  autoRefresh: boolean
  onToggleAutoRefresh: () => void
  onManualRefresh: () => void
  liveStatus: string
}

export const LiveClockBanner: React.FC<LiveClockBannerProps> = ({
  clock,
  lastSyncedUtc,
  isRefreshing,
  autoRefresh,
  onToggleAutoRefresh,
  onManualRefresh,
  liveStatus,
}) => {
  const active = clock.primaryActive
  const next = clock.nextSession

  return (
    <div className="rounded-2xl border border-slate-800 bg-gradient-to-br from-slate-900 via-slate-900 to-slate-950 p-4 sm:p-5 shadow-lg">
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-center">
        {/* Live Clocks (UTC + WIB) */}
        <div className="lg:col-span-4 flex flex-col gap-1.5 border-b lg:border-b-0 lg:border-r border-slate-800 pb-3 lg:pb-0 lg:pr-4">
          <div className="flex items-center gap-2 text-xs font-medium text-slate-400">
            <Clock className="w-3.5 h-3.5 text-sky-400" />
            <span>REAL-TIME CLOCK</span>
            <span className="ml-auto inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-[11px] font-semibold bg-emerald-500/15 text-emerald-400">
              <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse" />
              {liveStatus === 'LIVE' ? 'BINANCE LIVE' : liveStatus}
            </span>
          </div>
          <div className="flex items-baseline gap-4 flex-wrap">
            <div>
              <div className="text-2xl sm:text-3xl font-bold font-mono tabular-nums tracking-tight text-white">
                {clock.utcTime} <span className="text-xs font-semibold text-sky-400">UTC</span>
              </div>
              <div className="text-xs text-slate-400">{clock.utcDate}</div>
            </div>
            <div className="pl-3 border-l border-slate-800">
              <div className="text-lg sm:text-xl font-semibold font-mono tabular-nums text-slate-200">
                {clock.wibTime} <span className="text-xs font-medium text-amber-400">WIB</span>
              </div>
              <div className="text-[11px] text-slate-400">{clock.wibDate}</div>
            </div>
          </div>
        </div>

        {/* Current Active Session */}
        <div className="lg:col-span-4 flex flex-col gap-2 border-b lg:border-b-0 lg:border-r border-slate-800 pb-3 lg:pb-0 lg:pr-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span className="inline-flex items-center gap-1.5 font-medium">
              <Activity className="w-3.5 h-3.5 text-emerald-400" />
              CURRENT SESSION
            </span>
            {clock.isOverlap && (
              <span className="px-2 py-0.5 rounded-full text-[11px] font-semibold bg-amber-500/15 text-amber-300">
                HIGH LIQUIDITY OVERLAP
              </span>
            )}
          </div>

          <div className="flex items-center justify-between gap-2">
            <span className="text-lg sm:text-xl font-bold text-white">{clock.activeLabel}</span>
            {active && (
              <span className="text-xs font-mono tabular-nums text-emerald-400">
                {active.progressPct.toFixed(1)}% selesai
              </span>
            )}
          </div>

          {active ? (
            <div className="space-y-1">
              <div className="h-2 w-full rounded-full bg-slate-800 overflow-hidden">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-sky-500 to-emerald-400 transition-all duration-1000"
                  style={{ width: `${active.progressPct.toFixed(1)}%` }}
                />
              </div>
              <div className="flex justify-between text-[11px] font-mono text-slate-400">
                <span>{String(active.openHour).padStart(2, '0')}:00 UTC</span>
                <span>Sisa: {formatHMS(active.remainingSec)}</span>
                <span>{String(active.closeHour).padStart(2, '0')}:00 UTC</span>
              </div>
            </div>
          ) : (
            <div className="text-xs text-slate-400">
              Periode rollover sepi (21:00–00:00 UTC) &middot; Menunggu Asia Open
            </div>
          )}
        </div>

        {/* Next Session Open Countdown + Live Refresh Controls */}
        <div className="lg:col-span-4 flex flex-col gap-2">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span className="inline-flex items-center gap-1.5 font-medium">
              <Timer className="w-3.5 h-3.5 text-amber-400" />
              NEXT PRE-OPEN TARGET
            </span>
            <span className="font-mono text-[11px] text-slate-400">
              {next.name} ({String(next.openHour).padStart(2, '0')}:00 UTC)
            </span>
          </div>

          <div className="flex items-center justify-between gap-2">
            <div className="text-xl sm:text-2xl font-bold font-mono tabular-nums text-amber-300">
              {formatHMS(next.countdownSec)}
            </div>
            <div className="flex items-center gap-1.5">
              <button
                onClick={onToggleAutoRefresh}
                className={`px-2.5 py-1.5 rounded-lg text-xs font-medium border transition inline-flex items-center gap-1.5 cursor-pointer ${
                  autoRefresh
                    ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300'
                    : 'border-slate-700 bg-slate-800 text-slate-400'
                }`}
                title="Auto-refresh model detector tiap 30 detik"
              >
                <Radio className="w-3.5 h-3.5" />
                {autoRefresh ? 'Auto 30s' : 'Paused'}
              </button>
              <button
                onClick={onManualRefresh}
                disabled={isRefreshing}
                className="px-2.5 py-1.5 rounded-lg text-xs font-medium border border-sky-500/40 bg-sky-500/15 text-sky-300 hover:bg-sky-500/25 disabled:opacity-50 transition inline-flex items-center gap-1.5 cursor-pointer"
              >
                <RefreshCw className={`w-3.5 h-3.5 ${isRefreshing ? 'animate-spin' : ''}`} />
                Detect Now
              </button>
            </div>
          </div>

          <div className="flex items-center justify-between text-[11px] text-slate-400 font-mono">
            <span>
              {next.countdownSec <= 600
                ? 'PRE-OPEN LOCK WINDOW AKTIF'
                : 'Live preview (update hingga open)'}
            </span>
            <span>Sync: {lastSyncedUtc ? `${lastSyncedUtc.slice(11, 19)} UTC` : '—'}</span>
          </div>
        </div>
      </div>
    </div>
  )
}
