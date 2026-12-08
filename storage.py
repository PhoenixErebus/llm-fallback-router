import json
import os
import sqlite3
import threading
import time
from typing import Any, Dict, Optional


class SQLiteStore:
    """Thread-safe, zero-dependency SQLite store for router stats and response cache."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        if db_path != ":memory:":
            parent = os.path.dirname(os.path.abspath(db_path))
            if parent and not os.path.exists(parent):
                os.makedirs(parent, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._closed = False
        with self._lock:
            if db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS provider_stats (
                    provider TEXT PRIMARY KEY,
                    requests INTEGER NOT NULL DEFAULT 0,
                    successes INTEGER NOT NULL DEFAULT 0,
                    failures INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    total_latency_ms REAL NOT NULL DEFAULT 0.0,
                    estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
                    cache_hits INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS response_cache (
                    cache_key TEXT PRIMARY KEY,
                    expires_at REAL NOT NULL,
                    payload TEXT NOT NULL
                )
                """
            )
            self._conn.commit()

    def load_stats(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            if self._closed:
                return {}
            cur = self._conn.execute(
                """
                SELECT provider, requests, successes, failures,
                       total_tokens, total_latency_ms, estimated_cost_usd, cache_hits
                FROM provider_stats
                """
            )
            out: Dict[str, Dict[str, Any]] = {}
            for row in cur.fetchall():
                out[row[0]] = {
                    "requests": int(row[1]),
                    "successes": int(row[2]),
                    "failures": int(row[3]),
                    "total_tokens": int(row[4]),
                    "total_latency_ms": float(row[5]),
                    "estimated_cost_usd": float(row[6]),
                    "cache_hits": int(row[7]),
                }
            return out

    def save_provider_stat(self, provider: str, stat: Dict[str, Any]) -> None:
        with self._lock:
            if self._closed:
                return
            self._conn.execute(
                """
                INSERT INTO provider_stats (
                    provider, requests, successes, failures,
                    total_tokens, total_latency_ms, estimated_cost_usd, cache_hits
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(provider) DO UPDATE SET
                    requests = excluded.requests,
                    successes = excluded.successes,
                    failures = excluded.failures,
                    total_tokens = excluded.total_tokens,
                    total_latency_ms = excluded.total_latency_ms,
                    estimated_cost_usd = excluded.estimated_cost_usd,
                    cache_hits = excluded.cache_hits
                """,
                (
                    provider,
                    int(stat["requests"]),
                    int(stat["successes"]),
                    int(stat["failures"]),
                    int(stat["total_tokens"]),
                    float(stat["total_latency_ms"]),
                    float(stat["estimated_cost_usd"]),
                    int(stat["cache_hits"]),
                ),
            )
            self._conn.commit()

    def get_cache(self, cache_key: str) -> Optional[Dict[str, Any]]:
        now = time.time()
        with self._lock:
            if self._closed:
                return None
            cur = self._conn.execute(
                "SELECT expires_at, payload FROM response_cache WHERE cache_key = ?",
                (cache_key,),
            )
            row = cur.fetchone()
            if not row:
                return None
            expires_at, payload = float(row[0]), row[1]
            if now >= expires_at:
                self._conn.execute(
                    "DELETE FROM response_cache WHERE cache_key = ?",
                    (cache_key,),
                )
                self._conn.commit()
                return None
            return json.loads(payload)

    def set_cache(self, cache_key: str, expires_at: float, result: Dict[str, Any]) -> None:
        with self._lock:
            if self._closed:
                return
            self._conn.execute(
                """
                INSERT INTO response_cache (cache_key, expires_at, payload)
                VALUES (?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    expires_at = excluded.expires_at,
                    payload = excluded.payload
                """,
                (cache_key, float(expires_at), json.dumps(result)),
            )
            self._conn.commit()

    def clear_cache(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._conn.execute("DELETE FROM response_cache")
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True