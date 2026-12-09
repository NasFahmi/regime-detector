import type { LiveClockState, SessionName } from '../types'

interface SessionDef {
  name: SessionName
  openHour: number
  closeHour: number
  color: string
}

export const SESSIONS: SessionDef[] = [
  { name: 'Asia', openHour: 0, closeHour: 8, color: 'sky' },
  { name: 'London', openHour: 7, closeHour: 16, color: 'emerald' },
  { name: 'NY', openHour: 12, closeHour: 21, color: 'amber' },
]

export function formatHMS(totalSec: number): string {
  const s = Math.max(0, Math.floor(totalSec))
  const hh = String(Math.floor(s / 3600)).padStart(2, '0')
  const mm = String(Math.floor((s % 3600) / 60)).padStart(2, '0')
  const ss = String(s % 60).padStart(2, '0')
  return `${hh}:${mm}:${ss}`
}

export function formatTimeInTZ(date: Date, timeZone: string): string {
  return new Intl.DateTimeFormat('en-GB', {
    timeZone,
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
    hour12: false,
  }).format(date)
}

export function formatDateInTZ(date: Date, timeZone: string): string {
  return new Intl.DateTimeFormat('en-GB', {
    timeZone,
    weekday: 'short',
    day: '2-digit',
    month: 'short',
    year: 'numeric',
  }).format(date)
}

export function computeLiveSessionClock(nowDate: Date): LiveClockState {
  const nowMs = nowDate.getTime()
  const utcMidnight = Date.UTC(
    nowDate.getUTCFullYear(),
    nowDate.getUTCMonth(),
    nowDate.getUTCDate(),
    0,
    0,
    0,
    0
  )
  const hourMs = 3600 * 1000
  const dayMs = 24 * hourMs

  const active: LiveClockState['activeSessions'] = []
  const upcoming: LiveClockState['nextSession'][] = []

  for (const dayOff of [0, 1]) {
    const base = utcMidnight + dayOff * dayMs
    for (const s of SESSIONS) {
      const openMs = base + s.openHour * hourMs
      const closeMs = base + s.closeHour * hourMs
      if (nowMs >= openMs && nowMs < closeMs) {
        const elapsed = (nowMs - openMs) / 1000
        const total = (closeMs - openMs) / 1000
        active.push({
          ...s,
          openMs,
          closeMs,
          progressPct: Math.min(100, Math.max(0, (elapsed / total) * 100)),
          remainingSec: Math.max(0, total - elapsed),
        })
      } else if (openMs > nowMs) {
        upcoming.push({
          ...s,
          openMs,
          closeMs,
          countdownSec: (openMs - nowMs) / 1000,
        })
      }
    }
  }

  upcoming.sort((a, b) => a.openMs - b.openMs)
  active.sort((a, b) => a.openMs - b.openMs)

  const nextSession = upcoming[0]
  const primaryActive = active.length ? active[active.length - 1] : null
  const isOverlap = active.length > 1
  const activeLabel = active.length
    ? active.map((a) => a.name).join(' + ') + (isOverlap ? ' Overlap' : ' Session')
    : 'Dead Zone (21:00–00:00 UTC)'

  return {
    utcTime: formatTimeInTZ(nowDate, 'UTC'),
    utcDate: formatDateInTZ(nowDate, 'UTC'),
    wibTime: formatTimeInTZ(nowDate, 'Asia/Jakarta'),
    wibDate: formatDateInTZ(nowDate, 'Asia/Jakarta'),
    activeSessions: active,
    primaryActive,
    activeLabel,
    isOverlap,
    nextSession,
  }
}
