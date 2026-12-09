-- PostgreSQL 18 Schema for Market Regime Model Live Forward Testing (PRD §14.8)
-- Stores immutable pre-open predictions, real closed market session outcomes,
-- and raw 5m market bars for zero-lookahead forward-test verification.

-- 1. Pre-Open Model Predictions (immutable audit log)
CREATE TABLE IF NOT EXISTS regime_predictions (
    id                          BIGSERIAL PRIMARY KEY,
    symbol                      TEXT NOT NULL,
    session_name                TEXT NOT NULL CHECK (session_name IN ('Asia', 'London', 'NY')),
    target_open_utc             TIMESTAMPTZ NOT NULL,
    target_close_utc            TIMESTAMPTZ NOT NULL,
    decision_time_utc           TIMESTAMPTZ NOT NULL,
    forecast_status             TEXT NOT NULL CHECK (forecast_status IN ('PUBLISHED_PRE_OPEN', 'DISCARDED_MISSED_OPEN')),
    model_mode                  TEXT NOT NULL,
    eff_model_name              TEXT NOT NULL,
    vol_model_name              TEXT NOT NULL,
    eff_active                  BOOLEAN NOT NULL DEFAULT TRUE,

    -- Locked 252-session rolling thresholds at decision time
    er_th_low                   DOUBLE PRECISION NOT NULL,
    er_th_high                  DOUBLE PRECISION NOT NULL,
    rv_th_low                   DOUBLE PRECISION NOT NULL,
    rv_th_high                  DOUBLE PRECISION NOT NULL,

    -- Model A: Efficiency forecast
    eff_pred_class              TEXT NOT NULL,
    eff_gauge_score             DOUBLE PRECISION NOT NULL,
    eff_prob_ineff              DOUBLE PRECISION NOT NULL,
    eff_prob_neut               DOUBLE PRECISION NOT NULL,
    eff_prob_eff                DOUBLE PRECISION NOT NULL,

    -- Model B: Volatility forecast
    vol_pred_class              TEXT NOT NULL,
    vol_gauge_score             DOUBLE PRECISION NOT NULL,
    vol_prob_low                DOUBLE PRECISION NOT NULL,
    vol_prob_med                DOUBLE PRECISION NOT NULL,
    vol_prob_high               DOUBLE PRECISION NOT NULL,

    -- Market snapshot at decision time
    mark_price_at_decision      DOUBLE PRECISION,
    funding_rate_at_decision    DOUBLE PRECISION,
    open_interest_at_decision   DOUBLE PRECISION,
    obs_completeness_pct        DOUBLE PRECISION,
    features_json               JSONB,
    created_at                  TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    -- Enforce Telonics PRD §8/§13 integrity rule at database level!
    CONSTRAINT chk_pre_open_before_target CHECK (
        forecast_status <> 'PUBLISHED_PRE_OPEN' OR decision_time_utc < target_open_utc
    ),
    CONSTRAINT uq_prediction_session UNIQUE (symbol, session_name, target_open_utc)
);

CREATE INDEX IF NOT EXISTS idx_regime_predictions_lookup
    ON regime_predictions (symbol, target_open_utc DESC);

-- 2. Real Closed Session Market Outcomes (settled strictly after target_close_utc)
CREATE TABLE IF NOT EXISTS session_actuals (
    id                          BIGSERIAL PRIMARY KEY,
    symbol                      TEXT NOT NULL,
    session_name                TEXT NOT NULL CHECK (session_name IN ('Asia', 'London', 'NY')),
    target_open_utc             TIMESTAMPTZ NOT NULL,
    target_close_utc            TIMESTAMPTZ NOT NULL,
    bars_count_5m               INTEGER NOT NULL,
    open_price                  DOUBLE PRECISION NOT NULL,
    high_price                  DOUBLE PRECISION NOT NULL,
    low_price                   DOUBLE PRECISION NOT NULL,
    close_price                 DOUBLE PRECISION NOT NULL,
    session_return_pct          DOUBLE PRECISION NOT NULL,
    session_range_pct           DOUBLE PRECISION NOT NULL,
    volume_sum                  DOUBLE PRECISION NOT NULL,

    actual_er                   DOUBLE PRECISION NOT NULL,
    actual_rv                   DOUBLE PRECISION NOT NULL,
    actual_hurst                DOUBLE PRECISION,
    actual_entropy              DOUBLE PRECISION,

    -- Classified using the locked 252-session thresholds from pre-open
    actual_eff_class            TEXT NOT NULL CHECK (actual_eff_class IN ('Inefficient', 'Neutral', 'Efficient')),
    actual_vol_class            TEXT NOT NULL CHECK (actual_vol_class IN ('Rendah', 'Sedang', 'Tinggi')),

    -- Causal persistence baseline recorded alongside actuals
    persist_prev_eff_class      TEXT,
    persist_prev_vol_class      TEXT,
    settled_at                  TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT uq_actual_session UNIQUE (symbol, session_name, target_open_utc)
);

CREATE INDEX IF NOT EXISTS idx_session_actuals_lookup
    ON session_actuals (symbol, target_open_utc DESC);

-- 3. Raw 5-Minute Live Market Bars (for full replay & audit)
CREATE TABLE IF NOT EXISTS market_bars_5m (
    symbol                      TEXT NOT NULL,
    open_time_utc               TIMESTAMPTZ NOT NULL,
    close_time_utc              TIMESTAMPTZ NOT NULL,
    open                        DOUBLE PRECISION NOT NULL,
    high                        DOUBLE PRECISION NOT NULL,
    low                         DOUBLE PRECISION NOT NULL,
    close                       DOUBLE PRECISION NOT NULL,
    volume                      DOUBLE PRECISION NOT NULL,
    taker_buy_base              DOUBLE PRECISION,
    open_interest               DOUBLE PRECISION,
    funding_rate                DOUBLE PRECISION,
    inserted_at                 TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (symbol, open_time_utc)
);

-- 4. Evaluation View: Joins Valid Pre-Open Forecasts with Real Closed Outcomes
CREATE OR REPLACE VIEW v_forward_test_evaluation AS
SELECT
    p.symbol,
    p.session_name,
    p.target_open_utc,
    p.target_close_utc,
    p.decision_time_utc,
    p.forecast_status,
    p.model_mode,
    p.eff_active,
    p.eff_pred_class,
    p.eff_gauge_score,
    a.actual_eff_class,
    a.actual_er,
    (p.eff_pred_class = a.actual_eff_class) AS eff_hit,
    (a.persist_prev_eff_class = a.actual_eff_class) AS persist_eff_hit,
    p.vol_pred_class,
    p.vol_gauge_score,
    a.actual_vol_class,
    a.actual_rv,
    (p.vol_pred_class = a.actual_vol_class) AS vol_hit,
    (a.persist_prev_vol_class = a.actual_vol_class) AS persist_vol_hit,
    a.session_return_pct,
    a.session_range_pct,
    a.settled_at
FROM regime_predictions p
INNER JOIN session_actuals a
    ON p.symbol = a.symbol
   AND p.session_name = a.session_name
   AND p.target_open_utc = a.target_open_utc
WHERE p.forecast_status = 'PUBLISHED_PRE_OPEN';

-- 5. Summary Scoreboard View: Live Forward-Test Accuracy vs Persistence per Pair
CREATE OR REPLACE VIEW v_forward_test_summary AS
SELECT
    symbol,
    COUNT(*) AS n_settled,
    MIN(target_open_utc) AS first_session_utc,
    MAX(target_open_utc) AS last_session_utc,
    ROUND(AVG(CASE WHEN eff_hit THEN 1.0 ELSE 0.0 END)::numeric, 4) AS eff_acc,
    ROUND(AVG(CASE WHEN persist_eff_hit THEN 1.0 ELSE 0.0 END)::numeric, 4) AS persist_eff_acc,
    ROUND(AVG(CASE WHEN vol_hit THEN 1.0 ELSE 0.0 END)::numeric, 4) AS vol_acc,
    ROUND(AVG(CASE WHEN persist_vol_hit THEN 1.0 ELSE 0.0 END)::numeric, 4) AS persist_vol_acc
FROM v_forward_test_evaluation
GROUP BY symbol
ORDER BY symbol;

-- 6. Retrain-Ready Dataset View: Complete Input Features (JSONB) + Locked Thresholds + Actual Outcomes
CREATE OR REPLACE VIEW v_retrain_dataset AS
SELECT
    p.symbol,
    p.session_name,
    p.target_open_utc,
    p.target_close_utc,
    p.decision_time_utc,
    p.er_th_low,
    p.er_th_high,
    p.rv_th_low,
    p.rv_th_high,
    p.features_json -> 'features' AS input_features,
    a.actual_er,
    a.actual_rv,
    a.actual_eff_class,
    a.actual_vol_class,
    a.session_return_pct,
    a.session_range_pct,
    a.volume_sum
FROM regime_predictions p
INNER JOIN session_actuals a
    ON p.symbol = a.symbol
   AND p.session_name = a.session_name
   AND p.target_open_utc = a.target_open_utc
WHERE p.forecast_status = 'PUBLISHED_PRE_OPEN'
ORDER BY p.target_open_utc ASC;
