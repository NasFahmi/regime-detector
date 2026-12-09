"""PostgreSQL persistence layer for live forward-testing (PRD §14.8)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src.config import PROJECT_ROOT

SCHEMA_PATH = PROJECT_ROOT / "db" / "schema.sql"


def get_database_url() -> str | None:
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    url = os.getenv("DATABASE_URL", "").strip()
    return url or None


def _connect():
    import psycopg

    url = get_database_url()
    if not url:
        raise RuntimeError(
            "DATABASE_URL is not configured. Copy .env.example to .env and set your PostgreSQL connection string."
        )
    return psycopg.connect(url)


def is_db_configured() -> bool:
    return get_database_url() is not None


def init_schema(retries: int = 10, delay_sec: float = 2.0) -> None:
    import time

    sql = SCHEMA_PATH.read_text(encoding="utf-8")
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            with _connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(sql)
                conn.commit()
            return
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(delay_sec)
    if last_err is not None:
        raise last_err


def upsert_prediction(rec: dict[str, Any]) -> None:
    sql = """
    INSERT INTO regime_predictions (
        symbol, session_name, target_open_utc, target_close_utc, decision_time_utc,
        forecast_status, model_mode, eff_model_name, vol_model_name, eff_active,
        er_th_low, er_th_high, rv_th_low, rv_th_high,
        eff_pred_class, eff_gauge_score, eff_prob_ineff, eff_prob_neut, eff_prob_eff,
        vol_pred_class, vol_gauge_score, vol_prob_low, vol_prob_med, vol_prob_high,
        mark_price_at_decision, funding_rate_at_decision, open_interest_at_decision,
        obs_completeness_pct, features_json
    ) VALUES (
        %(symbol)s, %(session_name)s, %(target_open_utc)s, %(target_close_utc)s, %(decision_time_utc)s,
        %(forecast_status)s, %(model_mode)s, %(eff_model_name)s, %(vol_model_name)s, %(eff_active)s,
        %(er_th_low)s, %(er_th_high)s, %(rv_th_low)s, %(rv_th_high)s,
        %(eff_pred_class)s, %(eff_gauge_score)s, %(eff_prob_ineff)s, %(eff_prob_neut)s, %(eff_prob_eff)s,
        %(vol_pred_class)s, %(vol_gauge_score)s, %(vol_prob_low)s, %(vol_prob_med)s, %(vol_prob_high)s,
        %(mark_price_at_decision)s, %(funding_rate_at_decision)s, %(open_interest_at_decision)s,
        %(obs_completeness_pct)s, %(features_json)s::jsonb
    )
    ON CONFLICT (symbol, session_name, target_open_utc) DO NOTHING;
    """
    payload = {**rec, "features_json": json.dumps(rec.get("features_json") or {})}
    with _connect() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, payload)
        conn.commit()


def upsert_session_actual(rec: dict[str, Any]) -> None:
    sql = """
    INSERT INTO session_actuals (
        symbol, session_name, target_open_utc, target_close_utc,
        bars_count_5m, open_price, high_price, low_price, close_price,
        session_return_pct, session_range_pct, volume_sum,
        actual_er, actual_rv, actual_hurst, actual_entropy,
        actual_eff_class, actual_vol_class,
        persist_prev_eff_class, persist_prev_vol_class
    ) VALUES (
        %(symbol)s, %(session_name)s, %(target_open_utc)s, %(target_close_utc)s,
        %(bars_count_5m)s, %(open_price)s, %(high_price)s, %(low_price)s, %(close_price)s,
        %(session_return_pct)s, %(session_range_pct)s, %(volume_sum)s,
        %(actual_er)s, %(actual_rv)s, %(actual_hurst)s, %(actual_entropy)s,
        %(actual_eff_class)s, %(actual_vol_class)s,
        %(persist_prev_eff_class)s, %(persist_prev_vol_class)s
    )
    ON CONFLICT (symbol, session_name, target_open_utc) DO UPDATE SET
        bars_count_5m = EXCLUDED.bars_count_5m,
        actual_er = EXCLUDED.actual_er,
        actual_rv = EXCLUDED.actual_rv,
        actual_eff_class = EXCLUDED.actual_eff_class,
        actual_vol_class = EXCLUDED.actual_vol_class,
        settled_at = NOW();
    """
    with _connect() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, rec)
        conn.commit()


def upsert_bars_5m(rows: list[dict[str, Any]]) -> int:
    if not rows:
        return 0
    sql = """
    INSERT INTO market_bars_5m (
        symbol, open_time_utc, close_time_utc, open, high, low, close, volume,
        taker_buy_base, open_interest, funding_rate
    ) VALUES (
        %(symbol)s, %(open_time_utc)s, %(close_time_utc)s, %(open)s, %(high)s, %(low)s, %(close)s, %(volume)s,
        %(taker_buy_base)s, %(open_interest)s, %(funding_rate)s
    )
    ON CONFLICT (symbol, open_time_utc) DO NOTHING;
    """
    with _connect() as conn:
        with conn.cursor() as cur:
            cur.executemany(sql, rows)
        conn.commit()
    return len(rows)


def fetch_unsettled_predictions() -> list[dict[str, Any]]:
    """Return PUBLISHED_PRE_OPEN predictions whose target_close_utc has passed and have no session_actuals row yet."""
    sql = """
    SELECT
        p.symbol, p.session_name, p.target_open_utc, p.target_close_utc,
        p.er_th_low, p.er_th_high, p.rv_th_low, p.rv_th_high
    FROM regime_predictions p
    LEFT JOIN session_actuals a
        ON p.symbol = a.symbol
       AND p.session_name = a.session_name
       AND p.target_open_utc = a.target_open_utc
    WHERE p.forecast_status = 'PUBLISHED_PRE_OPEN'
      AND p.target_close_utc <= NOW() - INTERVAL '2 minutes'
      AND a.id IS NULL
    ORDER BY p.target_open_utc ASC;
    """
    from psycopg.rows import dict_row

    with _connect() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(sql)
            return list(cur.fetchall())


def fetch_forward_test_dashboard(limit_recent: int = 30) -> dict[str, Any]:
    """Fetch summary scoreboard + recent paired prediction-vs-actual records for API/Dashboard."""
    if not is_db_configured():
        return {"db_connected": False, "reason": "DATABASE_URL not configured in .env"}

    from psycopg.rows import dict_row

    try:
        with _connect() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute("SELECT * FROM v_forward_test_summary;")
                summary = [
                    {k: (float(v) if hasattr(v, "__float__") and not isinstance(v, (int, bool)) else (v.isoformat() if hasattr(v, "isoformat") else v)) for k, v in row.items()}
                    for row in cur.fetchall()
                ]
                cur.execute(
                    """
                    SELECT
                        p.symbol, p.session_name, p.target_open_utc, p.target_close_utc,
                        p.decision_time_utc, p.forecast_status, p.eff_active,
                        p.eff_pred_class, p.eff_gauge_score, a.actual_eff_class, a.actual_er,
                        (p.eff_pred_class = a.actual_eff_class) AS eff_hit,
                        p.vol_pred_class, p.vol_gauge_score, a.actual_vol_class, a.actual_rv,
                        (p.vol_pred_class = a.actual_vol_class) AS vol_hit,
                        a.session_return_pct
                    FROM regime_predictions p
                    LEFT JOIN session_actuals a
                        ON p.symbol = a.symbol
                       AND p.session_name = a.session_name
                       AND p.target_open_utc = a.target_open_utc
                    ORDER BY p.target_open_utc DESC, p.symbol ASC
                    LIMIT %s;
                    """,
                    (limit_recent,),
                )
                recent = [
                    {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in row.items()}
                    for row in cur.fetchall()
                ]
        return {"db_connected": True, "summary": summary, "recent": recent}
    except Exception as exc:
        return {"db_connected": False, "reason": str(exc)}
