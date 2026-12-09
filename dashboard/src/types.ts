export type PairSymbol = 'PAXGUSDT' | 'BTCUSDT' | 'ETHUSDT'
export type SessionName = 'Asia' | 'London' | 'NY'
export type ModelStatus = 'ACTIVE' | 'DISABLED'
export type TargetKey = 'eff' | 'vol'

export interface SessionWindowState {
  name: SessionName
  openHour: number
  closeHour: number
  color: string
  openMs: number
  closeMs: number
  progressPct?: number
  remainingSec?: number
  countdownSec?: number
}

export interface LiveClockState {
  utcTime: string
  utcDate: string
  wibTime: string
  wibDate: string
  activeSessions: (SessionWindowState & { progressPct: number; remainingSec: number })[]
  primaryActive: (SessionWindowState & { progressPct: number; remainingSec: number }) | null
  activeLabel: string
  isOverlap: boolean
  nextSession: SessionWindowState & { countdownSec: number }
}

export interface ForecastPrediction {
  source: string
  model_used: string
  n_features: number
  predicted_class: string
  gauge_score_0_100: number
  probabilities: Record<string, number>
}

export interface RealtimePairPayload {
  symbol: PairSymbol
  model_mode: string
  eff_status: ModelStatus
  vol_status: ModelStatus
  last_bar_utc: string
  ticker: {
    last_price: number
    mark_price: number
    change_24h_pct: number
    quote_vol_24h_usd: number
    live_funding_rate: number
    next_funding_time_ms: number
    live_open_interest: number
  }
  locked_252_thresholds: {
    er_p33: number
    er_p67: number
    rv_p33: number
    rv_p67: number
  }
  current_session_live: {
    session: SessionName
    open_utc: string
    close_utc: string
    progress_pct: number
    bars_elapsed_5m: number
    session_return_pct: number
    live_er: number | null
    live_er_regime: string
    live_rv: number | null
    live_rv_regime: string
    live_range_pct: number
    live_hurst: number | null
    live_entropy: number | null
    pre_open_forecast: {
      efficiency: ForecastPrediction
      volatility: ForecastPrediction
    }
  } | null
  next_session_forecast: {
    session: SessionName
    target_open_utc: string
    countdown_sec: number
    lock_status: 'READY_PRE_OPEN_LOCK' | 'LIVE_PREVIEW_UPDATING'
    obs_bars: number
    expected_obs_bars: number
    obs_completeness_pct: number
    efficiency: ForecastPrediction
    volatility: ForecastPrediction
  }
}

export interface RealtimeSnapshot {
  status: string
  warning?: string
  server_time_utc: string
  pairs: Record<PairSymbol, RealtimePairPayload>
}

export interface OosModelMetrics {
  winner: string
  n_features: number
  n_oos: number
  best_base_name: string
  best_base_acc: number
  acc: number
  macro_f1: number
  spearman_rho: number
  spearman_p: number
  tertiles: {
    bottom_tertile: number
    middle_tertile: number
    top_tertile: number
    spread_top_minus_bottom: number
  }
  ece: number
  brier: number
  cal_curve: { count: number; mean_pred_prob: number; empirical_rate: number }[]
  delta_acc: number
  mcnemar_p: number
  boot_rho_ci: [number, number]
  boot_acc_ci: [number, number]
  shuffle_acc: number
  quarterly: {
    quarter: string
    n: number
    accuracy: number
    persist_acc: number
    macro_f1: number
    spearman_rho: number
  }[]
}

export interface FeatureEntry {
  name: string
  imp: number
  type: string
  l1_zero: boolean
}

export interface StaticDashboardData {
  generated_at: string
  hourly: Record<PairSymbol, { hours: number[]; vol_m: number[]; rv_pct: number[] }>
  pairs: Record<
    PairSymbol,
    {
      label: string
      badge: string
      eff_status: ModelStatus
      vol_status: ModelStatus
      oos_period: string
      eff: OosModelMetrics
      vol: OosModelMetrics
      eff_features: FeatureEntry[]
      vol_features: FeatureEntry[]
      gold_ablation_vol?: { name: string; acc: number; rho: number; ece: number | null }[]
    }
  >
}
