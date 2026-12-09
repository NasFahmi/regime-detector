"""Local HTTP server providing live real-time regime detection API & serving the React.js dashboard."""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from src.config import OUTPUT_DIR, PROJECT_ROOT
from src.db import fetch_forward_test_dashboard, init_schema, is_db_configured
from src.realtime import RealtimeRegimeEngine

DASHBOARD_DIST = (
    PROJECT_ROOT / "dashboard" / "dist"
    if (PROJECT_ROOT / "dashboard" / "dist").exists()
    else PROJECT_ROOT / "dashboard-react" / "dist"
)
STATIC_DATA_PATH = OUTPUT_DIR / "dashboard" / "dashboard_data.json"


def make_handler(engine: RealtimeRegimeEngine):
    static_bytes = STATIC_DATA_PATH.read_bytes() if STATIC_DATA_PATH.exists() else b"{}"

    class RegimeHandler(BaseHTTPRequestHandler):
        def _send_cors(self):
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def _send_json(self, data: bytes | dict, status: int = 200):
            body = data if isinstance(data, bytes) else json.dumps(data).encode("utf-8")
            self.send_response(status)
            self._send_cors()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self):
            self.send_response(204)
            self._send_cors()
            self.end_headers()

        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            if path == "/api/health":
                return self._send_json({"ok": True, "service": "regime-detector-realtime"})

            if path == "/api/static":
                return self._send_json(static_bytes)

            if path == "/api/forward-test":
                return self._send_json(fetch_forward_test_dashboard(limit_recent=50))

            if path == "/api/realtime":
                force = qs.get("force", ["0"])[0] in ("1", "true", "yes")
                try:
                    snap = engine.get_realtime_snapshot(force=force)
                    return self._send_json(snap)
                except Exception as exc:
                    return self._send_json({"status": "ERROR", "error": str(exc)}, status=500)

            # Serve React production build from dashboard-react/dist/
            if DASHBOARD_DIST.exists():
                rel = path.lstrip("/") or "index.html"
                target = (DASHBOARD_DIST / rel).resolve()
                if not str(target).startswith(str(DASHBOARD_DIST.resolve())) or not target.is_file():
                    target = DASHBOARD_DIST / "index.html"
                ctype, _ = mimetypes.guess_type(str(target))
                body = target.read_bytes()
                self.send_response(200)
                self._send_cors()
                self.send_header("Content-Type", ctype or "application/octet-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            self._send_json({"error": "React build not found yet. Run npm run build in dashboard-react/."}, status=404)

        def log_message(self, fmt, *args):
            print(f"[API] {self.address_string()} - {fmt % args}", flush=True)

    return RegimeHandler


def _start_forward_test_recorder(engine: RealtimeRegimeEngine) -> None:
    """Background daemon thread recording pre-open predictions & settling actuals into PostgreSQL 24/7."""
    from scripts.forward_test_worker import log_upcoming_pre_open, settle_finished_sessions

    def _run():
        try:
            init_schema(retries=15, delay_sec=2.0)
            print("[Recorder] PostgreSQL schema ready — 24/7 forward-test recorder ACTIVE.", flush=True)
        except Exception as exc:
            print(f"[Recorder WARN] Could not initialize PostgreSQL schema: {exc}", flush=True)
            return

        while True:
            try:
                log_upcoming_pre_open(engine, max_minutes_before_open=5)
                settle_finished_sessions(engine)
            except Exception as exc:
                print(f"[Recorder ERROR] {exc}", flush=True)
            time.sleep(60)

    t = threading.Thread(target=_run, name="pg-forward-test-recorder", daemon=True)
    t.start()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run real-time Market Regime Detector API & React Dashboard server.")
    parser.add_argument("--host", default=os.getenv("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "8765")))
    parser.add_argument(
        "--with-recorder",
        action="store_true",
        default=os.getenv("ENABLE_FORWARD_TEST_RECORDER", "1") in ("1", "true", "yes"),
        help="Auto-record pre-open predictions & settle actuals to PostgreSQL when DATABASE_URL is set.",
    )
    args = parser.parse_args()

    print("[Server] Loading Parquet history & locked production models (PAXG Hybrid, BTCUSDT, ETHUSDT)...", flush=True)
    engine = RealtimeRegimeEngine()
    print("[Server] Warming initial live Binance Futures snapshot...", flush=True)
    snap = engine.get_realtime_snapshot(force=True)
    if snap.get("status") == "LIVE":
        print(f"[Server] Live sync OK @ {snap['server_time_utc']} | Active: {snap['clock']['active_label']}", flush=True)
    else:
        print(f"[Server WARN] Started in {snap.get('status')} mode: {snap.get('warning')}", flush=True)

    if args.with_recorder and is_db_configured():
        _start_forward_test_recorder(engine)
    elif args.with_recorder:
        print("[Recorder] DATABASE_URL not set — skipping PostgreSQL forward-test logging.", flush=True)

    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(f"[Server] Listening on http://{args.host}:{args.port} (API: /api/realtime, /api/static, /api/forward-test)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
