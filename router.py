from collections import deque
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Deque, Dict, Iterator, List, Optional, Tuple

from providers import (
    anthropic_stream_to_openai_chunks,
    anthropic_to_openai_response,
    normalize_provider,
    openai_to_anthropic_payload,
)
from storage import SQLiteStore


__version__ = "1.0.2"
__author__ = "PhoenixErebus - Phoenix who?"

VALID_STRATEGIES = ("priority", "round_robin", "lowest_latency", "lowest_cost")


class AllProvidersFailedError(RuntimeError):
    """Raised when every configured LLM provider fails, exceeds budget, or is on cooldown."""

    def __init__(self, errors: Dict[str, str]):
        self.errors = errors
        details = "; ".join(f"{name}: {msg}" for name, msg in errors.items())
        super().__init__(f"All providers failed ({details})")


class FallbackRouter:
    """Zero-dependency LLM router with presets, Anthropic support, routing strategies, caching, budgets, and SQLite persistence."""

    def __init__(
        self,
        providers: List[Dict[str, Any]],
        cooldown_seconds: int = 60,
        max_cooldown_seconds: int = 600,
        local_first: bool = True,
        default_timeout: int = 30,
        cache_ttl_seconds: int = 0,
        max_budget_usd: Optional[float] = None,
        db_path: Optional[str] = None,
        strategy: str = "priority",
        config_path: Optional[str] = None,
        max_log_entries: int = 100,
    ):
        if strategy not in VALID_STRATEGIES:
            raise ValueError(
                f"Unknown routing strategy {strategy!r}. Valid: {', '.join(VALID_STRATEGIES)}"
            )
        self.cooldown_seconds = cooldown_seconds
        self.max_cooldown_seconds = max_cooldown_seconds
        self.local_first = local_first
        self.default_timeout = default_timeout
        self.cache_ttl_seconds = cache_ttl_seconds
        self.max_budget_usd = max_budget_usd
        self.db_path = db_path
        self.strategy = strategy
        self.config_path = config_path

        normalized = [normalize_provider(p) for p in providers]
        self.providers = self._order_providers(normalized)

        self._lock = threading.RLock()
        self._rr_index: int = 0
        self._recent_logs: Deque[Dict[str, Any]] = deque(maxlen=max_log_entries)
        self._store: Optional[SQLiteStore] = SQLiteStore(db_path) if db_path else None
        self._cooldowns: Dict[str, float] = {}
        self._failure_counts: Dict[str, int] = {}
        self._cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self._cache_hits: int = 0
        self._stats: Dict[str, Dict[str, Any]] = {
            p["name"]: self._blank_stat() for p in self.providers
        }
        if self._store:
            saved = self._store.load_stats()
            for name, stat in saved.items():
                if name in self._stats:
                    self._stats[name].update(stat)
            self._cache_hits = sum(s["cache_hits"] for s in self._stats.values())

    @staticmethod
    def _blank_stat() -> Dict[str, Any]:
        return {
            "requests": 0,
            "successes": 0,
            "failures": 0,
            "total_tokens": 0,
            "total_latency_ms": 0.0,
            "estimated_cost_usd": 0.0,
            "cache_hits": 0,
        }

    def close(self) -> None:
        """Close the optional SQLite persistence store if open."""
        with self._lock:
            if self._store is not None:
                self._store.close()
                self._store = None

    def __enter__(self) -> "FallbackRouter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @classmethod
    def from_config(
        cls,
        config_path: str,
        db_path: Optional[str] = None,
        strategy: Optional[str] = None,
    ) -> "FallbackRouter":
        """Load router settings and provider list from a JSON config file."""
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        return cls(
            providers=cfg.get("providers", []),
            cooldown_seconds=cfg.get("cooldown_seconds", 60),
            max_cooldown_seconds=cfg.get("max_cooldown_seconds", 600),
            local_first=cfg.get("local_first", True),
            default_timeout=cfg.get("default_timeout", 30),
            cache_ttl_seconds=cfg.get("cache_ttl_seconds", 0),
            max_budget_usd=cfg.get("max_budget_usd"),
            db_path=db_path if db_path is not None else cfg.get("db_path"),
            strategy=strategy if strategy is not None else cfg.get("strategy", "priority"),
            config_path=config_path,
        )

    def reload_config(self) -> Dict[str, Any]:
        """Hot-reload providers and router settings from config_path without restarting."""
        if not self.config_path:
            raise ValueError("No config_path is attached to this router instance.")
        with open(self.config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        new_strategy = cfg.get("strategy", self.strategy)
        if new_strategy not in VALID_STRATEGIES:
            raise ValueError(
                f"Unknown routing strategy {new_strategy!r}. Valid: {', '.join(VALID_STRATEGIES)}"
            )
        new_local_first = cfg.get("local_first", self.local_first)
        normalized = [normalize_provider(p) for p in cfg.get("providers", [])]

        with self._lock:
            self.cooldown_seconds = cfg.get("cooldown_seconds", self.cooldown_seconds)
            self.max_cooldown_seconds = cfg.get("max_cooldown_seconds", self.max_cooldown_seconds)
            self.local_first = new_local_first
            self.default_timeout = cfg.get("default_timeout", self.default_timeout)
            self.cache_ttl_seconds = cfg.get("cache_ttl_seconds", self.cache_ttl_seconds)
            self.max_budget_usd = cfg.get("max_budget_usd")
            self.strategy = new_strategy
            self.providers = self._order_providers(normalized)

            saved = self._store.load_stats() if self._store else {}
            active_names = {p["name"] for p in self.providers}
            new_stats: Dict[str, Dict[str, Any]] = {}
            for p in self.providers:
                name = p["name"]
                if name in self._stats:
                    new_stats[name] = self._stats[name]
                elif name in saved:
                    new_stats[name] = dict(self._blank_stat(), **saved[name])
                else:
                    new_stats[name] = self._blank_stat()
            self._stats = new_stats
            for stale in list(self._cooldowns):
                if stale not in active_names:
                    self._cooldowns.pop(stale, None)
                    self._failure_counts.pop(stale, None)
            self._rr_index = 0
            self.clear_cache()
            return {
                "reloaded": True,
                "providers": len(self.providers),
                "strategy": self.strategy,
            }

    @staticmethod
    def _is_local(provider: Dict[str, Any]) -> bool:
        if "is_local" in provider:
            return bool(provider["is_local"])
        url = provider.get("base_url", "").lower()
        return "localhost" in url or "127.0.0.1" in url

    def _order_providers(self, providers: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not self.local_first:
            return list(providers)
        return sorted(providers, key=lambda p: not self._is_local(p))

    @staticmethod
    def _provider_unit_cost(provider: Dict[str, Any]) -> float:
        in_rate = provider.get("cost_per_1k_input")
        out_rate = provider.get("cost_per_1k_output")
        if in_rate is not None or out_rate is not None:
            return float(in_rate or 0.0) + float(out_rate or 0.0)
        return float(provider.get("cost_per_1k_tokens", 0.0) or 0.0)

    def _record_log(
        self,
        provider: str,
        model: str,
        status: str,
        latency_ms: float = 0.0,
        tokens: int = 0,
        cost_usd: float = 0.0,
        error: Optional[str] = None,
    ) -> None:
        entry = {
            "ts": round(time.time(), 3),
            "time": datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
            "provider": provider,
            "model": model,
            "status": status,
            "latency_ms": latency_ms,
            "tokens": tokens,
            "cost_usd": cost_usd,
            "error": error or "",
        }
        with self._lock:
            self._recent_logs.appendleft(entry)

    def get_recent_logs(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Return most recent request log entries, newest first."""
        with self._lock:
            return list(self._recent_logs)[: max(0, int(limit))]

    @staticmethod
    def _estimate_tokens(messages: List[Dict[str, Any]]) -> int:
        total_chars = 0
        for m in messages:
            content = m.get("content")
            if isinstance(content, str):
                total_chars += len(content)
            elif content is not None:
                total_chars += len(json.dumps(content))
            if m.get("tool_calls"):
                total_chars += len(json.dumps(m["tool_calls"]))
        return max(1, total_chars // 4)

    @staticmethod
    def _parse_retry_after(headers: Any) -> Optional[float]:
        """Parse numeric seconds or HTTP-date from a Retry-After response header."""
        if not headers:
            return None
        value = headers.get("Retry-After") or headers.get("retry-after")
        if not value:
            return None
        try:
            seconds = float(value)
            return seconds if seconds > 0 else None
        except (TypeError, ValueError):
            pass
        try:
            dt = parsedate_to_datetime(str(value))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            delta = dt.timestamp() - time.time()
            return delta if delta > 0 else None
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _calculate_cost(provider: Dict[str, Any], usage: Dict[str, Any]) -> float:
        prompt_tokens = usage.get("prompt_tokens", 0)
        completion_tokens = usage.get("completion_tokens", 0)
        total_tokens = usage.get("total_tokens", prompt_tokens + completion_tokens)
        in_rate = provider.get("cost_per_1k_input")
        out_rate = provider.get("cost_per_1k_output")
        if in_rate is not None or out_rate is not None:
            cost = (prompt_tokens / 1000.0) * float(in_rate or 0.0)
            cost += (completion_tokens / 1000.0) * float(out_rate or 0.0)
            return round(cost, 6)
        flat_rate = provider.get("cost_per_1k_tokens", 0.0)
        return round((total_tokens / 1000.0) * float(flat_rate), 6)

    @staticmethod
    def _build_chat_payload(
        model: str,
        messages: List[Dict[str, Any]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        stream: bool = False,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        response_format: Optional[Dict[str, Any]] = None,
        max_completion_tokens: Optional[int] = None,
        top_p: Optional[float] = None,
        stop: Optional[Any] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        if stream:
            payload["stream"] = True
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if max_completion_tokens is not None:
            payload["max_completion_tokens"] = max_completion_tokens
        if tools is not None:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        if response_format is not None:
            payload["response_format"] = response_format
        if top_p is not None:
            payload["top_p"] = top_p
        if stop is not None:
            payload["stop"] = stop
        return payload

    @staticmethod
    def _cache_key(
        messages: List[Dict[str, Any]],
        temperature: float,
        max_tokens: Optional[int],
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        response_format: Optional[Dict[str, Any]] = None,
        max_completion_tokens: Optional[int] = None,
        top_p: Optional[float] = None,
        stop: Optional[Any] = None,
        preferred_model: Optional[str] = None,
    ) -> str:
        key_obj: Dict[str, Any] = {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if max_completion_tokens is not None:
            key_obj["max_completion_tokens"] = max_completion_tokens
        if tools is not None:
            key_obj["tools"] = tools
        if tool_choice is not None:
            key_obj["tool_choice"] = tool_choice
        if response_format is not None:
            key_obj["response_format"] = response_format
        if top_p is not None:
            key_obj["top_p"] = top_p
        if stop is not None:
            key_obj["stop"] = stop
        if preferred_model and preferred_model != "auto":
            key_obj["preferred_model"] = preferred_model
        payload = json.dumps(key_obj, sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @staticmethod
    def _read_http_error_detail(exc: urllib.error.HTTPError) -> str:
        try:
            raw_err = exc.read().decode("utf-8", errors="replace").strip()
            if raw_err:
                return f" - {raw_err[:250]}"
        except Exception:
            pass
        return ""

    def _resolve_api_key(self, provider: Dict[str, Any]) -> Optional[str]:
        if provider.get("api_key"):
            return str(provider["api_key"])
        env_var = provider.get("api_key_env")
        if env_var:
            return os.environ.get(env_var)
        return None

    def _persist_stat(self, provider_name: str) -> None:
        if self._store and provider_name in self._stats:
            self._store.save_provider_stat(provider_name, self._stats[provider_name])

    def total_spend_usd(self) -> float:
        """Return total estimated USD spend across all providers."""
        with self._lock:
            return round(sum(s["estimated_cost_usd"] for s in self._stats.values()), 6)

    def total_cache_hits(self) -> int:
        """Return total cache hits across all providers."""
        with self._lock:
            return self._cache_hits

    def _within_budget(self, provider: Dict[str, Any]) -> bool:
        with self._lock:
            if self.max_budget_usd is not None and self.total_spend_usd() >= self.max_budget_usd:
                return False
            provider_cap = provider.get("max_budget_usd")
            if provider_cap is not None:
                spent = self._stats.get(provider["name"], {}).get("estimated_cost_usd", 0.0)
                if spent >= float(provider_cap):
                    return False
            return True

    def mark_failed(
        self,
        provider_name: str,
        retry_after: Optional[float] = None,
    ) -> float:
        """Apply Retry-After or exponential backoff cooldown to a failing provider."""
        with self._lock:
            failures = self._failure_counts.get(provider_name, 0) + 1
            self._failure_counts[provider_name] = failures
            if retry_after is not None and retry_after > 0:
                delay = min(float(retry_after), float(self.max_cooldown_seconds))
            else:
                delay = min(
                    self.cooldown_seconds * (2 ** (failures - 1)),
                    self.max_cooldown_seconds,
                )
            self._cooldowns[provider_name] = time.time() + delay
            if provider_name in self._stats:
                self._stats[provider_name]["failures"] += 1
                self._persist_stat(provider_name)
            return delay

    def mark_success(
        self,
        provider_name: str,
        latency_ms: float = 0.0,
        tokens: int = 0,
        cost_usd: float = 0.0,
    ) -> None:
        """Reset failure streak and record latency, token, and cost telemetry."""
        with self._lock:
            self._failure_counts[provider_name] = 0
            self._cooldowns.pop(provider_name, None)
            if provider_name in self._stats:
                stat = self._stats[provider_name]
                stat["successes"] += 1
                stat["total_latency_ms"] += latency_ms
                stat["total_tokens"] += tokens
                stat["estimated_cost_usd"] = round(stat["estimated_cost_usd"] + cost_usd, 6)
                self._persist_stat(provider_name)

    def reset_cooldowns(self) -> None:
        """Immediately clear all active provider cooldowns and failure streaks."""
        with self._lock:
            self._cooldowns.clear()
            self._failure_counts.clear()

    def clear_cache(self) -> None:
        """Clear all cached responses in memory and in optional SQLite store."""
        with self._lock:
            self._cache.clear()
            if self._store:
                self._store.clear_cache()

    def is_available(self, provider_name: str) -> bool:
        """Return True if the provider is outside its cooldown window."""
        with self._lock:
            return time.time() >= self._cooldowns.get(provider_name, 0.0)

    def _is_eligible(
        self,
        provider: Dict[str, Any],
        estimated_tokens: int,
        excluded: set,
    ) -> bool:
        name = provider["name"]
        if name in excluded or not self.is_available(name):
            return False
        if not self._within_budget(provider):
            return False
        max_ctx = provider.get("max_context")
        if max_ctx and estimated_tokens > max_ctx:
            return False
        return True

    def select_provider(
        self,
        estimated_tokens: int = 0,
        exclude: Optional[set] = None,
        preferred_model: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Pick an eligible provider using preferred_model and active routing strategy."""
        excluded = exclude or set()
        with self._lock:
            if preferred_model and preferred_model != "auto":
                for provider in self.providers:
                    if provider.get("model") == preferred_model or provider.get("name") == preferred_model:
                        if self._is_eligible(provider, estimated_tokens, excluded):
                            return provider

            eligible = [
                p for p in self.providers if self._is_eligible(p, estimated_tokens, excluded)
            ]
            if not eligible:
                return None

            if self.strategy == "round_robin":
                picked = eligible[self._rr_index % len(eligible)]
                self._rr_index += 1
                return picked

            if self.strategy == "lowest_latency":
                def _lat_key(p: Dict[str, Any]) -> float:
                    st = self._stats.get(p["name"], {})
                    succ = st.get("successes", 0)
                    return (st["total_latency_ms"] / succ) if succ > 0 else 0.0
                return min(eligible, key=_lat_key)

            if self.strategy == "lowest_cost":
                return min(eligible, key=self._provider_unit_cost)

            return eligible[0]

    def _build_request(
        self,
        provider: Dict[str, Any],
        endpoint: str,
        payload: Optional[Dict[str, Any]] = None,
    ) -> urllib.request.Request:
        base_url = provider["base_url"].rstrip("/")
        url = f"{base_url}/{endpoint.lstrip('/')}"
        api_format = provider.get("api_format", "openai")
        headers: Dict[str, str] = {
            "Content-Type": "application/json",
            "User-Agent": f"llm-fallback-router/{__version__} (Phoenix who?)",
        }
        api_key = self._resolve_api_key(provider)
        if api_key:
            auth_header = provider.get("auth_header")
            if auth_header:
                auth_prefix = provider.get("auth_prefix", "")
                headers[str(auth_header)] = f"{auth_prefix}{api_key}"
            elif api_format == "anthropic":
                headers["x-api-key"] = api_key
            else:
                headers["Authorization"] = f"Bearer {api_key}"
        if api_format == "anthropic":
            headers["anthropic-version"] = str(provider.get("anthropic_version", "2023-06-01"))
        extra_headers = provider.get("extra_headers")
        if isinstance(extra_headers, dict):
            for k, v in extra_headers.items():
                headers[str(k)] = str(v)
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        return urllib.request.Request(url, data=data, headers=headers)

    def _prepare_provider_payload(
        self,
        provider: Dict[str, Any],
        payload: Dict[str, Any],
    ) -> Tuple[str, Dict[str, Any]]:
        req_payload = dict(payload)
        extra_body = provider.get("extra_body")
        if isinstance(extra_body, dict):
            req_payload.update(extra_body)
        if provider.get("api_format") == "anthropic":
            return "messages", openai_to_anthropic_payload(req_payload)
        return "chat/completions", req_payload

    def _send_request(
        self,
        provider: Dict[str, Any],
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        endpoint, req_payload = self._prepare_provider_payload(provider, payload)
        req = self._build_request(provider, endpoint, req_payload)
        timeout = provider.get("timeout", self.default_timeout)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        if provider.get("api_format") == "anthropic":
            return anthropic_to_openai_response(raw, provider["model"])
        return raw

    def _lookup_cache(self, cache_key: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            cached_entry = self._cache.get(cache_key)
            hit_data: Optional[Dict[str, Any]] = None
            if cached_entry and time.time() < cached_entry[0]:
                hit_data = dict(cached_entry[1])
            elif self._store:
                stored = self._store.get_cache(cache_key)
                if stored is not None:
                    hit_data = dict(stored)
                    self._cache[cache_key] = (time.time() + self.cache_ttl_seconds, dict(stored))
            if hit_data is None:
                return None
            self._cache_hits += 1
            cached_provider = hit_data.get("provider")
            if cached_provider in self._stats:
                self._stats[cached_provider]["cache_hits"] += 1
                self._persist_stat(cached_provider)
            hit_data["cached"] = True
            hit_data["latency_ms"] = 0.0
            self._record_log(
                provider=str(cached_provider or "cache"),
                model=str(hit_data.get("model", "")),
                status="cached",
                latency_ms=0.0,
                tokens=0,
                cost_usd=0.0,
            )
            return hit_data

    def chat(
        self,
        messages: List[Dict[str, Any]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        use_cache: bool = True,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        response_format: Optional[Dict[str, Any]] = None,
        max_completion_tokens: Optional[int] = None,
        top_p: Optional[float] = None,
        stop: Optional[Any] = None,
        preferred_model: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Send a chat completion request with caching and automatic provider fallback."""
        cache_key = None
        if use_cache and self.cache_ttl_seconds > 0:
            cache_key = self._cache_key(
                messages,
                temperature,
                max_tokens,
                tools=tools,
                tool_choice=tool_choice,
                response_format=response_format,
                max_completion_tokens=max_completion_tokens,
                top_p=top_p,
                stop=stop,
                preferred_model=preferred_model,
            )
            hit = self._lookup_cache(cache_key)
            if hit is not None:
                return hit

        estimated_tokens = self._estimate_tokens(messages)
        attempted: set = set()
        errors: Dict[str, str] = {}
        streamed_chars = 0

        while True:
            with self._lock:
                provider = self.select_provider(
                    estimated_tokens=estimated_tokens,
                    exclude=attempted,
                    preferred_model=preferred_model,
                )
                if not provider:
                    break
                name = provider["name"]
                attempted.add(name)
                self._stats[name]["requests"] += 1
                self._persist_stat(name)

            payload = self._build_chat_payload(
                model=provider["model"],
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                tools=tools,
                tool_choice=tool_choice,
                response_format=response_format,
                max_completion_tokens=max_completion_tokens,
                top_p=top_p,
                stop=stop,
            )

            start = time.perf_counter()
            try:
                raw = self._send_request(provider, payload)
                latency_ms = round((time.perf_counter() - start) * 1000, 2)
                message = raw["choices"][0]["message"]
                content = message.get("content")
                tool_calls = message.get("tool_calls")
                usage = raw.get("usage", {})
                total_tokens = usage.get("total_tokens", 0)
                cost_usd = self._calculate_cost(provider, usage)
                self.mark_success(
                    name,
                    latency_ms=latency_ms,
                    tokens=total_tokens,
                    cost_usd=cost_usd,
                )
                self._record_log(
                    provider=name,
                    model=provider["model"],
                    status="ok",
                    latency_ms=latency_ms,
                    tokens=total_tokens,
                    cost_usd=cost_usd,
                )
                result: Dict[str, Any] = {
                    "provider": name,
                    "model": provider["model"],
                    "content": content,
                    "tool_calls": tool_calls,
                    "usage": usage,
                    "latency_ms": latency_ms,
                    "estimated_cost_usd": cost_usd,
                    "cached": False,
                    "raw": raw,
                }
                if cache_key is not None:
                    expires_at = time.time() + self.cache_ttl_seconds
                    with self._lock:
                        self._cache[cache_key] = (expires_at, dict(result))
                        if self._store:
                            self._store.set_cache(cache_key, expires_at, dict(result))
                return result
            except urllib.error.HTTPError as exc:
                latency_ms = round((time.perf_counter() - start) * 1000, 2)
                retry_after = self._parse_retry_after(getattr(exc, "headers", None))
                detail = self._read_http_error_detail(exc)
                if exc.code not in (400, 422):
                    self.mark_failed(name, retry_after=retry_after)
                suffix = f" (Retry-After: {retry_after:.0f}s)" if retry_after else ""
                err_msg = f"HTTP {exc.code}: {exc.reason}{suffix}{detail}"
                errors[name] = err_msg
                self._record_log(name, provider["model"], "error", latency_ms=latency_ms, error=err_msg)
            except (urllib.error.URLError, TimeoutError, KeyError, ValueError) as exc:
                latency_ms = round((time.perf_counter() - start) * 1000, 2)
                self.mark_failed(name)
                err_msg = str(exc)
                errors[name] = err_msg
                self._record_log(name, provider["model"], "error", latency_ms=latency_ms, error=err_msg)

        raise AllProvidersFailedError(errors or {"router": "No eligible providers available"})

    def chat_stream_events(
        self,
        messages: List[Dict[str, Any]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        response_format: Optional[Dict[str, Any]] = None,
        max_completion_tokens: Optional[int] = None,
        top_p: Optional[float] = None,
        stop: Optional[Any] = None,
        preferred_model: Optional[str] = None,
    ) -> Iterator[Tuple[str, str, str]]:
        """Yield (provider_name, model_name, raw_sse_json) tuples with pre-stream fallback."""
        estimated_tokens = self._estimate_tokens(messages)
        attempted: set = set()
        errors: Dict[str, str] = {}
        streamed_chars = 0

        while True:
            with self._lock:
                provider = self.select_provider(
                    estimated_tokens=estimated_tokens,
                    exclude=attempted,
                    preferred_model=preferred_model,
                )
                if not provider:
                    break
                name = provider["name"]
                attempted.add(name)
                self._stats[name]["requests"] += 1
                self._persist_stat(name)

            payload = self._build_chat_payload(
                model=provider["model"],
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
                tools=tools,
                tool_choice=tool_choice,
                response_format=response_format,
                max_completion_tokens=max_completion_tokens,
                top_p=top_p,
                stop=stop,
            )

            start = time.perf_counter()
            yielded = False
            streamed_chars = 0
            try:
                endpoint, req_payload = self._prepare_provider_payload(provider, payload)
                req = self._build_request(provider, endpoint, req_payload)
                timeout = provider.get("timeout", self.default_timeout)
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    if provider.get("api_format") == "anthropic":
                        for data_str in anthropic_stream_to_openai_chunks(resp, provider["model"]):
                            try:
                                _chunk = json.loads(data_str)
                                _choices = _chunk.get("choices") or []
                                if _choices:
                                    streamed_chars += len((_choices[0].get("delta") or {}).get("content") or "")
                            except Exception:
                                streamed_chars += len(data_str)
                            yielded = True
                            yield name, provider["model"], data_str
                    else:
                        for raw_line in resp:
                            line = raw_line.decode("utf-8").strip()
                            if not line.startswith("data: "):
                                continue
                            data_str = line[6:]
                            if data_str == "[DONE]":
                                break
                            try:
                                _chunk = json.loads(data_str)
                                _choices = _chunk.get("choices") or []
                                if _choices:
                                    streamed_chars += len((_choices[0].get("delta") or {}).get("content") or "")
                            except Exception:
                                streamed_chars += len(data_str)
                            yielded = True
                            yield name, provider["model"], data_str
                    latency_ms = round((time.perf_counter() - start) * 1000, 2)
                    est_completion = max(1, streamed_chars // 4) if streamed_chars > 0 else 0
                    est_prompt = self._estimate_tokens(messages) if est_completion > 0 else 0
                    est_total = est_prompt + est_completion
                    est_usage = {"prompt_tokens": est_prompt, "completion_tokens": est_completion, "total_tokens": est_total}
                    cost = self._calculate_cost(provider, est_usage)
                    self.mark_success(name, latency_ms=latency_ms, tokens=est_total, cost_usd=cost)
                    self._record_log(name, provider["model"], "ok", latency_ms=latency_ms, tokens=est_total, cost_usd=cost)
                    return
            except urllib.error.HTTPError as exc:
                latency_ms = round((time.perf_counter() - start) * 1000, 2)
                retry_after = self._parse_retry_after(getattr(exc, "headers", None))
                detail = self._read_http_error_detail(exc)
                if exc.code not in (400, 422):
                    self.mark_failed(name, retry_after=retry_after)
                err_msg = f"HTTP {exc.code}: {exc.reason}{detail}"
                self._record_log(name, provider["model"], "error", latency_ms=latency_ms, error=err_msg)
                if yielded:
                    raise
                errors[name] = err_msg
            except (urllib.error.URLError, TimeoutError, ValueError) as exc:
                latency_ms = round((time.perf_counter() - start) * 1000, 2)
                self.mark_failed(name)
                err_msg = str(exc)
                self._record_log(name, provider["model"], "error", latency_ms=latency_ms, error=err_msg)
                if yielded:
                    raise
                errors[name] = err_msg

        raise AllProvidersFailedError(errors or {"router": "No eligible providers available"})

    def chat_stream(
        self,
        messages: List[Dict[str, Any]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        response_format: Optional[Dict[str, Any]] = None,
        max_completion_tokens: Optional[int] = None,
        top_p: Optional[float] = None,
        stop: Optional[Any] = None,
        preferred_model: Optional[str] = None,
    ) -> Iterator[str]:
        """Stream response text tokens over SSE with automatic fallback before stream starts."""
        for _, _, data_str in self.chat_stream_events(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            tools=tools,
            tool_choice=tool_choice,
            response_format=response_format,
            max_completion_tokens=max_completion_tokens,
            top_p=top_p,
            stop=stop,
            preferred_model=preferred_model,
        ):
            chunk = json.loads(data_str)
            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta", {})
            if delta.get("content"):
                yield delta["content"]

    def health_check(self, timeout: int = 5) -> Dict[str, Dict[str, Any]]:
        """Ping each provider's /models endpoint to verify reachability."""
        results: Dict[str, Dict[str, Any]] = {}
        for provider in self.providers:
            name = provider["name"]
            start = time.perf_counter()
            try:
                req = self._build_request(provider, "models")
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    latency_ms = round((time.perf_counter() - start) * 1000, 2)
                    results[name] = {"ok": resp.status == 200, "latency_ms": latency_ms}
            except Exception as exc:
                results[name] = {"ok": False, "error": str(exc)}
        return results

    def benchmark(
        self,
        prompt: str = "Reply with the single word: OK.",
        max_tokens: int = 16,
    ) -> List[Dict[str, Any]]:
        """Test every configured provider directly and measure latency and throughput."""
        results: List[Dict[str, Any]] = []
        payload_base = {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }
        for provider in self.providers:
            payload = dict(payload_base, model=provider["model"])
            start = time.perf_counter()
            try:
                raw = self._send_request(provider, payload)
                elapsed_s = max(0.001, time.perf_counter() - start)
                usage = raw.get("usage", {})
                content_text = raw["choices"][0]["message"].get("content") or ""
                completion_tokens = usage.get("completion_tokens") or max(
                    1, len(content_text) // 4
                )
                results.append(
                    {
                        "provider": provider["name"],
                        "model": provider["model"],
                        "ok": True,
                        "latency_ms": round(elapsed_s * 1000, 1),
                        "tokens_per_sec": round(completion_tokens / elapsed_s, 1),
                    }
                )
            except Exception as exc:
                results.append(
                    {
                        "provider": provider["name"],
                        "model": provider["model"],
                        "ok": False,
                        "latency_ms": round((time.perf_counter() - start) * 1000, 1),
                        "error": str(exc),
                    }
                )
        return results

    def get_stats(self) -> Dict[str, Dict[str, Any]]:
        """Return per-provider request counts, latency, spend, cache hits, and cooldown status."""
        now = time.time()
        summary: Dict[str, Dict[str, Any]] = {}
        with self._lock:
            for name, stat in self._stats.items():
                successes = stat["successes"]
                avg_latency = round(stat["total_latency_ms"] / successes, 2) if successes else 0.0
                remaining = max(0.0, round(self._cooldowns.get(name, 0.0) - now, 1))
                summary[name] = {
                    "requests": stat["requests"],
                    "successes": successes,
                    "failures": stat["failures"],
                    "total_tokens": stat["total_tokens"],
                    "avg_latency_ms": avg_latency,
                    "estimated_cost_usd": stat["estimated_cost_usd"],
                    "cooldown_remaining_s": remaining,
                    "cache_hits": stat["cache_hits"],
                }
        return summary
