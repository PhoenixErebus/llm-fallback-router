import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import time
from typing import Any, Dict, List, Optional, Type

from dashboard import DASHBOARD_HTML
from router import AllProvidersFailedError, FallbackRouter, __version__


def _build_handler(
    router: FallbackRouter,
    quiet: bool = False,
    api_key: Optional[str] = None,
) -> Type[BaseHTTPRequestHandler]:
    class RouterProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            if not quiet:
                super().log_message(format, *args)

        def _send_cors_headers(self) -> None:
            origin = self.headers.get("Origin", "")
            if origin.startswith(("http://127.0.0.1", "http://localhost", "https://127.0.0.1", "https://localhost")):
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, X-API-Key")

        def _send_json(
            self,
            status: int,
            payload: Dict[str, Any],
            extra_headers: Optional[Dict[str, str]] = None,
        ) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self._send_cors_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            if extra_headers:
                for key, value in extra_headers.items():
                    self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, status: int, html: str) -> None:
            body = html.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _check_auth(self) -> bool:
            if not api_key:
                return True
            auth = self.headers.get("Authorization", "")
            token = ""
            if auth.lower().startswith("bearer "):
                token = auth[7:].strip()
            elif self.headers.get("X-API-Key"):
                token = self.headers.get("X-API-Key", "").strip()
            if token and hmac.compare_digest(token, api_key):
                return True
            self._send_json(
                401,
                {"error": {"message": "Unauthorized: invalid or missing API key", "type": "authentication_error"}},
            )
            return False

        def _read_json_body(self) -> Optional[Dict[str, Any]]:
            length_str = self.headers.get("Content-Length", "0")
            try:
                length = int(length_str)
            except ValueError:
                self._send_json(400, {"error": {"message": "Invalid Content-Length"}})
                return None
            if length <= 0:
                self._send_json(400, {"error": {"message": "Empty request body"}})
                return None
            if length > 10 * 1024 * 1024:
                self._send_json(413, {"error": {"message": "Request body exceeds 10 MB limit"}})
                return None
            raw = self.rfile.read(length)
            try:
                data = json.loads(raw.decode("utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("JSON body must be an object")
                return data
            except (UnicodeDecodeError, ValueError) as exc:
                self._send_json(400, {"error": {"message": f"Invalid JSON: {exc}"}})
                return None

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self._send_cors_headers()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0].rstrip("/") or "/"

            if path == "/":
                self._send_json(
                    200,
                    {
                        "service": "llm-fallback-router",
                        "version": __version__,
                        "strategy": router.strategy,
                        "auth_required": bool(api_key),
                        "signature": "Phoenix who?",
                        "endpoints": [
                            "GET /dashboard",
                            "GET /v1/models",
                            "POST /v1/chat/completions",
                            "GET /stats",
                            "GET /logs",
                            "GET /health",
                            "POST /admin/reset",
                            "POST /admin/reload",
                        ],
                    },
                )
                return

            if path == "/dashboard":
                self._send_html(200, DASHBOARD_HTML)
                return

            if not self._check_auth():
                return

            if path == "/v1/models":
                now = int(time.time())
                models = [
                    {
                        "id": "auto",
                        "object": "model",
                        "created": now,
                        "owned_by": "llm-fallback-router",
                    }
                ]
                for provider in router.providers:
                    models.append(
                        {
                            "id": provider["model"],
                            "object": "model",
                            "created": now,
                            "owned_by": provider["name"],
                        }
                    )
                self._send_json(200, {"object": "list", "data": models})
                return

            if path == "/stats":
                self._send_json(
                    200,
                    {
                        "version": __version__,
                        "strategy": router.strategy,
                        "total_spend_usd": router.total_spend_usd(),
                        "total_cache_hits": router.total_cache_hits(),
                        "providers": router.get_stats(),
                    },
                )
                return

            if path == "/logs":
                self._send_json(200, {"logs": router.get_recent_logs()})
                return

            if path == "/health":
                results = router.health_check()
                overall_ok = any(item.get("ok") for item in results.values())
                self._send_json(200 if overall_ok else 503, {"ok": overall_ok, "providers": results})
                return

            self._send_json(404, {"error": {"message": f"Unknown endpoint: {path}"}})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0].rstrip("/")

            if not self._check_auth():
                return

            if path == "/admin/reset":
                router.reset_cooldowns()
                router.clear_cache()
                self._send_json(200, {"status": "reset"})
                return

            if path == "/admin/reload":
                try:
                    info = router.reload_config()
                    self._send_json(200, info)
                except Exception as exc:
                    self._send_json(400, {"error": {"message": f"Reload failed: {exc}"}})
                return

            if path != "/v1/chat/completions":
                self._send_json(404, {"error": {"message": f"Unknown endpoint: {path}"}})
                return

            body = self._read_json_body()
            if body is None:
                return

            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                self._send_json(400, {"error": {"message": "'messages' must be a non-empty list"}})
                return

            raw_model = body.get("model")
            preferred_model = str(raw_model).strip() if isinstance(raw_model, str) and raw_model.strip() else None
            raw_temp = body.get("temperature", 0.7)
            try:
                temperature = float(raw_temp) if raw_temp is not None else 0.7
            except (TypeError, ValueError):
                self._send_json(400, {"error": {"message": "'temperature' must be a number"}})
                return
            max_tokens = body.get("max_tokens")
            max_completion_tokens = body.get("max_completion_tokens")
            tools = body.get("tools")
            tool_choice = body.get("tool_choice")
            response_format = body.get("response_format")
            top_p = body.get("top_p")
            stop = body.get("stop")
            stream = bool(body.get("stream", False))

            if stream:
                self._handle_stream(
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
                return

            try:
                result = router.chat(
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
                )
            except AllProvidersFailedError as exc:
                self._send_json(
                    503,
                    {"error": {"message": str(exc), "type": "all_providers_failed"}},
                )
                return

            extra_headers = {
                "X-Router-Provider": result["provider"],
                "X-Router-Model": result["model"],
                "X-Router-Latency-Ms": str(result["latency_ms"]),
                "X-Router-Cache": "HIT" if result.get("cached") else "MISS",
            }
            self._send_json(200, result["raw"], extra_headers=extra_headers)

        def _handle_stream(
            self,
            messages: Any,
            temperature: float,
            max_tokens: Optional[int],
            tools: Optional[List[Dict[str, Any]]] = None,
            tool_choice: Optional[Any] = None,
            response_format: Optional[Dict[str, Any]] = None,
            max_completion_tokens: Optional[int] = None,
            top_p: Optional[float] = None,
            stop: Optional[Any] = None,
            preferred_model: Optional[str] = None,
        ) -> None:
            stream_iter = router.chat_stream_events(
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
            )
            try:
                first_event = next(stream_iter, None)
            except AllProvidersFailedError as exc:
                self._send_json(
                    503,
                    {"error": {"message": str(exc), "type": "all_providers_failed"}},
                )
                return

            provider_name = first_event[0] if first_event else "none"
            self.send_response(200)
            self._send_cors_headers()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("X-Router-Provider", provider_name)
            self.end_headers()

            try:
                if first_event is not None:
                    self.wfile.write(f"data: {first_event[2]}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    for _, _, data_str in stream_iter:
                        self.wfile.write(f"data: {data_str}\n\n".encode("utf-8"))
                        self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return

    return RouterProxyHandler


def create_server(
    router: FallbackRouter,
    host: str = "127.0.0.1",
    port: int = 8787,
    quiet: bool = False,
    api_key: Optional[str] = None,
) -> ThreadingHTTPServer:
    """Create a multi-threaded OpenAI-compatible proxy server bound to host:port."""
    handler_cls = _build_handler(router, quiet=quiet, api_key=api_key)
    return ThreadingHTTPServer((host, port), handler_cls)


def serve(
    router: FallbackRouter,
    host: str = "127.0.0.1",
    port: int = 8787,
    api_key: Optional[str] = None,
) -> None:
    """Start the proxy server and block until interrupted with Ctrl+C."""
    server = create_server(router, host=host, port=port, quiet=False, api_key=api_key)
    print(f"llm-fallback-router v{__version__} listening on http://{host}:{port}/v1")
    print(f"Live dashboard: http://{host}:{port}/dashboard")
    print(
        f"Strategy: {router.strategy} | Providers: {len(router.providers)} | "
        f"Auth: {'enabled' if api_key else 'open'} | Press Ctrl+C to stop."
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down proxy server...")
    finally:
        server.server_close()