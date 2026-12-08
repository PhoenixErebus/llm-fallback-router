import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Iterator, List, Optional


class AllProvidersFailedError(RuntimeError):
    """Raised when every configured LLM provider fails or is on cooldown."""

    def __init__(self, errors: Dict[str, str]):
        self.errors = errors
        details = "; ".join(f"{name}: {msg}" for name, msg in errors.items())
        super().__init__(f"All providers failed ({details})")


class FallbackRouter:
    """Zero-dependency LLM router with fallback, backoff, streaming, and metrics."""

    def __init__(
        self,
        providers: List[Dict[str, Any]],
        cooldown_seconds: int = 60,
        max_cooldown_seconds: int = 600,
        local_first: bool = True,
        default_timeout: int = 30,
    ):
        self.cooldown_seconds = cooldown_seconds
        self.max_cooldown_seconds = max_cooldown_seconds
        self.local_first = local_first
        self.default_timeout = default_timeout
        self.providers = self._order_providers(providers)

        self._cooldowns: Dict[str, float] = {}
        self._failure_counts: Dict[str, int] = {}
        self._stats: Dict[str, Dict[str, Any]] = {
            p["name"]: {
                "requests": 0,
                "successes": 0,
                "failures": 0,
                "total_tokens": 0,
                "total_latency_ms": 0.0,
            }
            for p in self.providers
        }

    @classmethod
    def from_config(cls, config_path: str) -> "FallbackRouter":
        """Load router settings and provider list from a JSON config file."""
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        return cls(
            providers=cfg.get("providers", []),
            cooldown_seconds=cfg.get("cooldown_seconds", 60),
            max_cooldown_seconds=cfg.get("max_cooldown_seconds", 600),
            local_first=cfg.get("local_first", True),
            default_timeout=cfg.get("default_timeout", 30),
        )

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
    def _estimate_tokens(messages: List[Dict[str, str]]) -> int:
        total_chars = sum(len(m.get("content", "")) for m in messages)
        return max(1, total_chars // 4)

    def _resolve_api_key(self, provider: Dict[str, Any]) -> Optional[str]:
        if provider.get("api_key"):
            return str(provider["api_key"])
        env_var = provider.get("api_key_env")
        if env_var:
            return os.environ.get(env_var)
        return None

    def mark_failed(self, provider_name: str) -> float:
        """Apply exponential backoff cooldown to a failing provider."""
        failures = self._failure_counts.get(provider_name, 0) + 1
        self._failure_counts[provider_name] = failures
        delay = min(
            self.cooldown_seconds * (2 ** (failures - 1)),
            self.max_cooldown_seconds,
        )
        self._cooldowns[provider_name] = time.time() + delay
        if provider_name in self._stats:
            self._stats[provider_name]["failures"] += 1
        return delay

    def mark_success(
        self,
        provider_name: str,
        latency_ms: float = 0.0,
        tokens: int = 0,
    ) -> None:
        """Reset failure streak and record latency/token telemetry."""
        self._failure_counts[provider_name] = 0
        self._cooldowns.pop(provider_name, None)
        if provider_name in self._stats:
            stat = self._stats[provider_name]
            stat["successes"] += 1
            stat["total_latency_ms"] += latency_ms
            stat["total_tokens"] += tokens

    def is_available(self, provider_name: str) -> bool:
        """Return True if the provider is outside its cooldown window."""
        return time.time() >= self._cooldowns.get(provider_name, 0.0)

    def select_provider(
        self,
        estimated_tokens: int = 0,
        exclude: Optional[set] = None,
    ) -> Optional[Dict[str, Any]]:
        """Pick the highest-priority available provider that fits the prompt."""
        excluded = exclude or set()
        for provider in self.providers:
            name = provider["name"]
            if name in excluded or not self.is_available(name):
                continue
            max_ctx = provider.get("max_context")
            if max_ctx and estimated_tokens > max_ctx:
                continue
            return provider
        return None

    def _build_request(
        self,
        provider: Dict[str, Any],
        endpoint: str,
        payload: Optional[Dict[str, Any]] = None,
    ) -> urllib.request.Request:
        base_url = provider["base_url"].rstrip("/")
        url = f"{base_url}/{endpoint.lstrip('/')}"
        headers = {"Content-Type": "application/json", "User-Agent": "llm-fallback-router/0.2"}
        api_key = self._resolve_api_key(provider)
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        return urllib.request.Request(url, data=data, headers=headers)

    def _send_request(
        self,
        provider: Dict[str, Any],
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        req = self._build_request(provider, "chat/completions", payload)
        timeout = provider.get("timeout", self.default_timeout)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Send a chat completion request with automatic provider fallback."""
        estimated_tokens = self._estimate_tokens(messages)
        attempted: set = set()
        errors: Dict[str, str] = {}

        while True:
            provider = self.select_provider(
                estimated_tokens=estimated_tokens,
                exclude=attempted,
            )
            if not provider:
                break

            name = provider["name"]
            attempted.add(name)
            self._stats[name]["requests"] += 1

            payload: Dict[str, Any] = {
                "model": provider["model"],
                "messages": messages,
                "temperature": temperature,
            }
            if max_tokens is not None:
                payload["max_tokens"] = max_tokens

            start = time.perf_counter()
            try:
                raw = self._send_request(provider, payload)
                latency_ms = round((time.perf_counter() - start) * 1000, 2)
                content = raw["choices"][0]["message"]["content"]
                usage = raw.get("usage", {})
                total_tokens = usage.get("total_tokens", 0)
                self.mark_success(name, latency_ms=latency_ms, tokens=total_tokens)
                return {
                    "provider": name,
                    "model": provider["model"],
                    "content": content,
                    "usage": usage,
                    "latency_ms": latency_ms,
                    "raw": raw,
                }
            except urllib.error.HTTPError as exc:
                self.mark_failed(name)
                errors[name] = f"HTTP {exc.code}: {exc.reason}"
            except (urllib.error.URLError, TimeoutError, KeyError, ValueError) as exc:
                self.mark_failed(name)
                errors[name] = str(exc)

        raise AllProvidersFailedError(errors or {"router": "No eligible providers available"})

    def chat_stream(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
    ) -> Iterator[str]:
        """Stream response tokens over SSE with automatic fallback before stream starts."""
        estimated_tokens = self._estimate_tokens(messages)
        attempted: set = set()
        errors: Dict[str, str] = {}

        while True:
            provider = self.select_provider(
                estimated_tokens=estimated_tokens,
                exclude=attempted,
            )
            if not provider:
                break

            name = provider["name"]
            attempted.add(name)
            self._stats[name]["requests"] += 1

            payload: Dict[str, Any] = {
                "model": provider["model"],
                "messages": messages,
                "temperature": temperature,
                "stream": True,
            }
            if max_tokens is not None:
                payload["max_tokens"] = max_tokens

            start = time.perf_counter()
            try:
                req = self._build_request(provider, "chat/completions", payload)
                timeout = provider.get("timeout", self.default_timeout)
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    for raw_line in resp:
                        line = raw_line.decode("utf-8").strip()
                        if not line.startswith("data: "):
                            continue
                        data_str = line[6:]
                        if data_str == "[DONE]":
                            break
                        chunk = json.loads(data_str)
                        delta = chunk["choices"][0].get("delta", {})
                        if "content" in delta and delta["content"]:
                            yield delta["content"]
                latency_ms = round((time.perf_counter() - start) * 1000, 2)
                self.mark_success(name, latency_ms=latency_ms)
                return
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ValueError) as exc:
                self.mark_failed(name)
                errors[name] = str(exc)

        raise AllProvidersFailedError(errors or {"router": "No eligible providers available"})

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

    def get_stats(self) -> Dict[str, Dict[str, Any]]:
        """Return per-provider request counts, average latency, and cooldown status."""
        now = time.time()
        summary: Dict[str, Dict[str, Any]] = {}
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
                "cooldown_remaining_s": remaining,
            }
        return summary
