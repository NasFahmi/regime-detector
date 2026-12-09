import React, { useCallback, useEffect, useState } from 'react'
import { Radio, BarChart3, LineChart, Clock, Layers, Database } from 'lucide-react'
import type { RealtimeSnapshot, StaticDashboardData } from './types'
import { computeLiveSessionClock } from './utils/sessionClock'
import { LiveClockBanner } from './components/LiveClockBanner'
import { RealtimeDetectorTab } from './components/RealtimeDetectorTab'
import { ForwardTestTab } from './components/ForwardTestTab'
import {
  OosScoreboardTab,
  DeepDiveTab,
  HourlyProfileTab,
  FeatureDriversTab,
} from './components/OosAnalyticsTabs'

type TabId = 'realtime' | 'forwardtest' | 'scoreboard' | 'deepdive' | 'hourly' | 'features'

const TABS: { id: TabId; label: string; icon: React.ComponentType<{ className?: string }> }[] = [
  { id: 'realtime', label: '1. Real-Time Detector', icon: Radio },
  { id: 'forwardtest', label: '2. Forward-Test DB', icon: Database },
  { id: 'scoreboard', label: '3. OOS Scoreboard', icon: BarChart3 },
  { id: 'deepdive', label: '4. Deep Dive & Kalibrasi', icon: LineChart },
  { id: 'hourly', label: '5. Profil 24 Jam UTC', icon: Clock },
  { id: 'features', label: '6. Feature Drivers', icon: Layers },
]

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>('realtime')
  const [nowDate, setNowDate] = useState<Date>(() => new Date())
  const [realtimeData, setRealtimeData] = useState<RealtimeSnapshot | null>(null)
  const [staticData, setStaticData] = useState<StaticDashboardData | null>(null)
  const [isRefreshing, setIsRefreshing] = useState<boolean>(false)
  const [autoRefresh, setAutoRefresh] = useState<boolean>(true)
  const [liveStatus, setLiveStatus] = useState<string>('CONNECTING')

  // 1-second ticking real-time clock
  useEffect(() => {
    const id = setInterval(() => setNowDate(new Date()), 1000)
    return () => clearInterval(id)
  }, [])

  // Load static OOS analytics bundle once
  useEffect(() => {
    fetch('/api/static')
      .then((r) => r.json())
      .then((data: StaticDashboardData) => setStaticData(data))
      .catch(() => {})
  }, [])

  const fetchRealtime = useCallback(async (force = false) => {
    setIsRefreshing(true)
    try {
      const res = await fetch(`/api/realtime${force ? '?force=1' : ''}`)
      const json: RealtimeSnapshot = await res.json()
      if (json.status === 'LIVE' || json.status === 'STALE_CACHE' || json.status === 'OFFLINE_FALLBACK') {
        setRealtimeData(json)
        setLiveStatus(json.status === 'LIVE' ? 'LIVE' : 'OFFLINE CACHE')
      } else {
        setLiveStatus('ERROR')
      }
    } catch {
      setLiveStatus('OFFLINE')
    } finally {
      setIsRefreshing(false)
    }
  }, [])

  useEffect(() => {
    fetchRealtime(false)
  }, [fetchRealtime])

  useEffect(() => {
    if (!autoRefresh) return
    const id = setInterval(() => fetchRealtime(true), 30_000)
    return () => clearInterval(id)
  }, [autoRefresh, fetchRealtime])

  const clock = computeLiveSessionClock(nowDate)

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 py-5 space-y-5">
        <header className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
          <div>
            <h1 className="text-xl sm:text-2xl font-bold tracking-tight text-white">
              Market Regime Detector <span className="text-sky-400">Real-Time</span>
            </h1>
            <p className="text-xs sm:text-sm text-slate-400">
              PAXGUSDT (Gold Hybrid) &middot; BTCUSDT &middot; ETHUSDT &middot; Telonics-style 5m Zero-Lookahead Regime Engine
            </p>
          </div>
          <div className="flex items-center gap-2 text-xs font-mono text-slate-400">
            <span className="px-2.5 py-1 rounded-md border border-slate-800 bg-slate-900">React + TypeScript</span>
            <span className="px-2.5 py-1 rounded-md border border-slate-800 bg-slate-900">252-Sesi Rolling</span>
          </div>
        </header>

        <LiveClockBanner
          clock={clock}
          lastSyncedUtc={realtimeData?.server_time_utc}
          isRefreshing={isRefreshing}
          autoRefresh={autoRefresh}
          onToggleAutoRefresh={() => setAutoRefresh((v) => !v)}
          onManualRefresh={() => fetchRealtime(true)}
          liveStatus={liveStatus}
        />

        {realtimeData?.warning && (
          <div className="rounded-xl border border-amber-500/35 bg-amber-950/30 px-4 py-2.5 text-xs text-amber-200">
            <strong>Mode Fallback:</strong> {realtimeData.warning}
          </div>
        )}

        <nav className="flex gap-2 overflow-x-auto whitespace-nowrap pb-1">
          {TABS.map(({ id, label, icon: Icon }) => {
            const selected = activeTab === id
            return (
              <button
                key={id}
                onClick={() => setActiveTab(id)}
                className={`px-3.5 py-2 rounded-lg text-xs sm:text-sm font-medium border transition inline-flex items-center gap-1.5 cursor-pointer ${
                  selected
                    ? 'bg-sky-500 text-slate-950 border-sky-400 font-semibold'
                    : 'bg-slate-900 text-slate-300 border-slate-800 hover:border-slate-600'
                }`}
              >
                <Icon className="w-4 h-4" />
                {label}
              </button>
            )
          })}
        </nav>

        <main>
          {activeTab === 'realtime' && (
            <RealtimeDetectorTab realtimeData={realtimeData} isLoading={isRefreshing} />
          )}
          {activeTab === 'forwardtest' && <ForwardTestTab />}
          {activeTab === 'scoreboard' && <OosScoreboardTab staticData={staticData} />}
          {activeTab === 'deepdive' && <DeepDiveTab staticData={staticData} />}
          {activeTab === 'hourly' && <HourlyProfileTab staticData={staticData} />}
          {activeTab === 'features' && <FeatureDriversTab staticData={staticData} />}
        </main>
      </div>
    </div>
  )
}
