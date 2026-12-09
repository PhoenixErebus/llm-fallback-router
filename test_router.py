from pathlib import Path
import io
import json
import os
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from unittest.mock import patch

from proxy import create_server
from router import AllProvidersFailedError, FallbackRouter, __version__


class TestFallbackRouter(unittest.TestCase):
    def setUp(self):
        self.providers = [
            {
                "name": "cloud-large",
                "base_url": "https://api.example.com/v1",
                "model": "llama-70b",
                "max_context": 128000,
                "cost_per_1k_input": 0.0,
                "cost_per_1k_output": 0.0,
            },
            {
                "name": "local-small",
                "base_url": "http://localhost:8080/v1",
                "model": "qwen-local",
                "max_context": 4096,
                "cost_per_1k_input": 0.0,
                "cost_per_1k_output": 0.0,
            },
        ]

    def test_local_first_ordering(self):
        router = FallbackRouter(self.providers, local_first=True)
        self.assertEqual(router.select_provider()["name"], "local-small")

    def test_respects_context_window_limit(self):
        router = FallbackRouter(self.providers, local_first=True)
        selected = router.select_provider(estimated_tokens=10000)
        self.assertEqual(selected["name"], "cloud-large")

    def test_exponential_backoff_cooldown(self):
        router = FallbackRouter(self.providers, cooldown_seconds=10, max_cooldown_seconds=35)
        self.assertEqual(router.mark_failed("local-small"), 10)
        self.assertEqual(router.mark_failed("local-small"), 20)
        self.assertEqual(router.mark_failed("local-small"), 35)
        router.mark_success("local-small")
        self.assertTrue(router.is_available("local-small"))
        self.assertEqual(router.mark_failed("local-small"), 10)

    def test_respects_retry_after_header_on_429(self):
        router = FallbackRouter(self.providers, local_first=True, cooldown_seconds=10)
        rate_limit_error = urllib.error.HTTPError(
            "http://localhost:8080/v1/chat/completions",
            429,
            "Too Many Requests",
            {"Retry-After": "120"},
            io.BytesIO(b"rate limited"),
        )
        self.addCleanup(rate_limit_error.close)
        fake_response = {
            "choices": [{"message": {"content": "Hello from backup!"}}],
            "usage": {"total_tokens": 42},
        }

        with patch.object(
            FallbackRouter,
            "_send_request",
            side_effect=[rate_limit_error, fake_response],
        ):
            result = router.chat([{"role": "user", "content": "Hi"}])

        self.assertEqual(result["provider"], "cloud-large")
        self.assertEqual(result["content"], "Hello from backup!")
        self.assertGreater(router.get_stats()["local-small"]["cooldown_remaining_s"], 100)

    def test_provider_recovers_after_cooldown(self):
        router = FallbackRouter(self.providers, cooldown_seconds=1)
        router.mark_failed("local-small")
        self.assertFalse(router.is_available("local-small"))
        time.sleep(1.1)
        self.assertTrue(router.is_available("local-small"))

    def test_response_caching_and_bypass(self):
        router = FallbackRouter(self.providers, local_first=True, cache_ttl_seconds=60)
        fake_response = {
            "choices": [{"message": {"content": "Cached reply"}}],
            "usage": {"total_tokens": 25},
        }
        messages = [{"role": "user", "content": "What is 2+2?"}]

        with patch.object(FallbackRouter, "_send_request", return_value=fake_response) as mock_send:
            first = router.chat(messages)
            second = router.chat(messages)
            third = router.chat(messages, use_cache=False)

        self.assertFalse(first["cached"])
        self.assertTrue(second["cached"])
        self.assertFalse(third["cached"])
        self.assertEqual(mock_send.call_count, 2)
        stats = router.get_stats()
        self.assertEqual(stats["local-small"]["cache_hits"], 1)
        self.assertEqual(stats["cloud-large"]["cache_hits"], 0)
        self.assertEqual(router.total_cache_hits(), 1)

    def test_tools_and_response_format_passthrough(self):
        router = FallbackRouter(self.providers, local_first=True, cache_ttl_seconds=60)
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
            }
        ]
        tool_call_response = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "get_weather", "arguments": '{"city":"Tokyo"}'},
                            }
                        ],
                    }
                }
            ],
            "usage": {"total_tokens": 30},
        }
        messages = [
            {"role": "user", "content": "Weather in Tokyo?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": tool_call_response["choices"][0]["message"]["tool_calls"],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": '{"temp_c": 18}'},
        ]

        with patch.object(FallbackRouter, "_send_request", return_value=tool_call_response) as mock_send:
            first = router.chat(
                messages,
                tools=tools,
                tool_choice="auto",
                max_completion_tokens=128,
                top_p=0.9,
                stop=["END"],
            )
            second = router.chat(
                messages,
                response_format={"type": "json_object"},
                max_completion_tokens=128,
            )

        self.assertIsNone(first["content"])
        self.assertEqual(first["tool_calls"][0]["function"]["name"], "get_weather")
        self.assertFalse(second["cached"])
        self.assertEqual(mock_send.call_count, 2)

        first_payload = mock_send.call_args_list[0][0][1]
        self.assertEqual(first_payload["tools"], tools)
        self.assertEqual(first_payload["tool_choice"], "auto")
        self.assertEqual(first_payload["max_completion_tokens"], 128)
        self.assertEqual(first_payload["top_p"], 0.9)
        self.assertEqual(first_payload["stop"], ["END"])

        second_payload = mock_send.call_args_list[1][0][1]
        self.assertEqual(second_payload["response_format"], {"type": "json_object"})

    def test_chat_stream_ignores_empty_choices_chunk(self):
        router = FallbackRouter(self.providers, local_first=True)
        fake_events = [
            ("local-small", "qwen-local", '{"choices":[{"delta":{"content":"Hi"}}]}'),
            ("local-small", "qwen-local", '{"choices":[],"usage":{"total_tokens":5}}'),
        ]
        with patch.object(FallbackRouter, "chat_stream_events", return_value=iter(fake_events)):
            tokens = list(router.chat_stream([{"role": "user", "content": "Hi"}]))
        self.assertEqual(tokens, ["Hi"])

    def test_budget_guardrail_skips_exhausted_provider(self):
        priced_providers = [
            {
                "name": "paid-primary",
                "base_url": "https://api.paid.example/v1",
                "model": "gpt-big",
                "cost_per_1k_input": 1.0,
                "cost_per_1k_output": 1.0,
                "max_budget_usd": 0.5,
            },
            {
                "name": "free-backup",
                "base_url": "https://api.free.example/v1",
                "model": "llama-free",
                "cost_per_1k_input": 0.0,
                "cost_per_1k_output": 0.0,
            },
        ]
        router = FallbackRouter(priced_providers, local_first=False)
        fake_response = {
            "choices": [{"message": {"content": "OK"}}],
            "usage": {"prompt_tokens": 500, "completion_tokens": 500, "total_tokens": 1000},
        }

        with patch.object(FallbackRouter, "_send_request", return_value=fake_response):
            first = router.chat([{"role": "user", "content": "First"}])
            second = router.chat([{"role": "user", "content": "Second"}])

        self.assertEqual(first["provider"], "paid-primary")
        self.assertEqual(first["estimated_cost_usd"], 1.0)
        self.assertEqual(second["provider"], "free-backup")
        self.assertEqual(router.total_spend_usd(), 1.0)

    def test_raises_when_all_providers_fail(self):
        router = FallbackRouter(self.providers)
        with patch.object(
            FallbackRouter,
            "_send_request",
            side_effect=TimeoutError("Request timed out"),
        ):
            with self.assertRaises(AllProvidersFailedError) as ctx:
                router.chat([{"role": "user", "content": "Hi"}])
        self.assertIn("local-small", ctx.exception.errors)
        self.assertIn("cloud-large", ctx.exception.errors)

    def test_tracks_stats_and_tokens(self):
        router = FallbackRouter(self.providers, local_first=True)
        fake_response = {
            "choices": [{"message": {"content": "Done"}}],
            "usage": {"total_tokens": 120},
        }
        with patch.object(FallbackRouter, "_send_request", return_value=fake_response):
            router.chat([{"role": "user", "content": "Test"}])

        stats = router.get_stats()["local-small"]
        self.assertEqual(stats["requests"], 1)
        self.assertEqual(stats["successes"], 1)
        self.assertEqual(stats["failures"], 0)
        self.assertEqual(stats["total_tokens"], 120)

    def test_benchmark_measures_all_providers(self):
        router = FallbackRouter(self.providers, local_first=True)
        fake_response = {
            "choices": [{"message": {"content": "OK"}}],
            "usage": {"completion_tokens": 10},
        }
        with patch.object(
            FallbackRouter,
            "_send_request",
            side_effect=[fake_response, TimeoutError("unreachable")],
        ):
            results = router.benchmark()

        self.assertEqual(len(results), 2)
        self.assertTrue(results[0]["ok"])
        self.assertGreater(results[0]["tokens_per_sec"], 0)
        self.assertFalse(results[1]["ok"])

    def test_loads_from_json_config(self):
        cfg = {
            "cooldown_seconds": 45,
            "local_first": False,
            "cache_ttl_seconds": 120,
            "max_budget_usd": 2.5,
            "providers": self.providers,
        }
        fd, path = tempfile.mkstemp(suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(cfg, f)
            router = FallbackRouter.from_config(path)
            self.assertEqual(router.cooldown_seconds, 45)
            self.assertEqual(router.cache_ttl_seconds, 120)
            self.assertEqual(router.max_budget_usd, 2.5)
            self.assertEqual(router.select_provider()["name"], "cloud-large")
        finally:
            os.unlink(path)


class TestProxyServer(unittest.TestCase):
    def setUp(self):
        self.providers = [
            {
                "name": "local-small",
                "base_url": "http://localhost:8080/v1",
                "model": "qwen-local",
                "max_context": 4096,
            },
            {
                "name": "cloud-backup",
                "base_url": "https://api.example.com/v1",
                "model": "llama-70b",
                "max_context": 128000,
            },
        ]
        self.router = FallbackRouter(self.providers, cache_ttl_seconds=60)
        self.server = create_server(self.router, host="127.0.0.1", port=0, quiet=True)
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def test_proxy_root_and_models_endpoints(self):
        with urllib.request.urlopen(f"{self.base_url}/") as resp:
            self.assertEqual(resp.status, 200)
            info = json.loads(resp.read().decode("utf-8"))
        self.assertEqual(info["service"], "llm-fallback-router")
        self.assertEqual(info["version"], __version__)

        with urllib.request.urlopen(f"{self.base_url}/v1/models") as resp:
            self.assertEqual(resp.status, 200)
            models = json.loads(resp.read().decode("utf-8"))
        model_ids = [m["id"] for m in models["data"]]
        self.assertIn("auto", model_ids)
        self.assertIn("qwen-local", model_ids)

    def test_proxy_chat_completions_and_cache_headers(self):
        fake_response = {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "choices": [{"message": {"role": "assistant", "content": "Proxy works!"}}],
            "usage": {"total_tokens": 18},
        }
        body = json.dumps(
            {"model": "auto", "messages": [{"role": "user", "content": "Ping"}]}
        ).encode("utf-8")

        with patch.object(FallbackRouter, "_send_request", return_value=fake_response):
            req1 = urllib.request.Request(
                f"{self.base_url}/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req1) as resp1:
                self.assertEqual(resp1.status, 200)
                self.assertEqual(resp1.headers.get("X-Router-Provider"), "local-small")
                self.assertEqual(resp1.headers.get("X-Router-Cache"), "MISS")
                data1 = json.loads(resp1.read().decode("utf-8"))
                self.assertEqual(data1["choices"][0]["message"]["content"], "Proxy works!")

            req2 = urllib.request.Request(
                f"{self.base_url}/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req2) as resp2:
                self.assertEqual(resp2.status, 200)
                self.assertEqual(resp2.headers.get("X-Router-Cache"), "HIT")

        with urllib.request.urlopen(f"{self.base_url}/stats") as resp:
            stats = json.loads(resp.read().decode("utf-8"))
        self.assertEqual(stats["total_cache_hits"], 1)
        self.assertEqual(stats["providers"]["local-small"]["cache_hits"], 1)
        self.assertEqual(stats["providers"]["cloud-backup"]["cache_hits"], 0)

    def test_proxy_forwards_tools_and_response_format(self):
        fake_response = {
            "id": "chatcmpl-tools",
            "object": "chat.completion",
            "choices": [{"message": {"role": "assistant", "content": '{"ok":true}'}}],
            "usage": {"total_tokens": 12},
        }
        tools = [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}]
        body = json.dumps(
            {
                "model": "auto",
                "messages": [{"role": "user", "content": "Return json"}],
                "tools": tools,
                "tool_choice": "auto",
                "response_format": {"type": "json_object"},
                "max_completion_tokens": 64,
                "top_p": 0.95,
                "stop": ["\n\n"],
            }
        ).encode("utf-8")

        with patch.object(FallbackRouter, "_send_request", return_value=fake_response) as mock_send:
            req = urllib.request.Request(
                f"{self.base_url}/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req) as resp:
                self.assertEqual(resp.status, 200)

        sent_payload = mock_send.call_args[0][1]
        self.assertEqual(sent_payload["tools"], tools)
        self.assertEqual(sent_payload["tool_choice"], "auto")
        self.assertEqual(sent_payload["response_format"], {"type": "json_object"})
        self.assertEqual(sent_payload["max_completion_tokens"], 64)
        self.assertEqual(sent_payload["top_p"], 0.95)
        self.assertEqual(sent_payload["stop"], ["\n\n"])

    def test_proxy_streaming_sse(self):
        fake_events = [
            ("local-small", "qwen-local", '{"choices":[{"delta":{"content":"Hello "}}]}'),
            ("local-small", "qwen-local", '{"choices":[{"delta":{"content":"world"}}]}'),
        ]
        body = json.dumps(
            {
                "model": "auto",
                "messages": [{"role": "user", "content": "Stream test"}],
                "stream": True,
            }
        ).encode("utf-8")

        with patch.object(FallbackRouter, "chat_stream_events", return_value=iter(fake_events)):
            req = urllib.request.Request(
                f"{self.base_url}/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req) as resp:
                self.assertEqual(resp.status, 200)
                self.assertIn("text/event-stream", resp.headers.get("Content-Type", ""))
                raw_sse = resp.read().decode("utf-8")

        self.assertIn("Hello ", raw_sse)
        self.assertIn("data: [DONE]", raw_sse)

    def test_proxy_validation_and_503_on_failure(self):
        bad_req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps({"messages": []}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(bad_req)
        self.assertEqual(ctx.exception.code, 400)
        ctx.exception.close()

        valid_req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps({"messages": [{"role": "user", "content": "Fail"}]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with patch.object(FallbackRouter, "_send_request", side_effect=TimeoutError("down")):
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(valid_req)
        self.assertEqual(ctx.exception.code, 503)
        ctx.exception.close()


class TestV050Upgrades(unittest.TestCase):
    def test_provider_presets_and_custom_headers(self):
        router = FallbackRouter(
            providers=[
                {"preset": "openrouter", "extra_headers": {"HTTP-Referer": "https://example.local"}},
                {"preset": "ollama"},
                {
                    "name": "azure-custom",
                    "base_url": "https://example.openai.azure.com/openai/deployments/gpt",
                    "model": "gpt-4o",
                    "api_key": "az-secret",
                    "auth_header": "api-key",
                    "auth_prefix": "",
                    "extra_body": {"user": "router-test"},
                },
            ],
            local_first=True,
        )
        self.assertEqual(router.providers[0]["name"], "ollama")
        self.assertEqual(router.providers[0]["base_url"], "http://127.0.0.1:11434/v1")
        or_prov = next(p for p in router.providers if p["name"] == "openrouter")
        self.assertEqual(or_prov["extra_headers"]["X-Title"], "llm-fallback-router")
        self.assertEqual(or_prov["extra_headers"]["HTTP-Referer"], "https://example.local")

        az_prov = next(p for p in router.providers if p["name"] == "azure-custom")
        endpoint, body = router._prepare_provider_payload(az_prov, {"model": "gpt-4o", "messages": []})
        self.assertEqual(endpoint, "chat/completions")
        self.assertEqual(body["user"], "router-test")
        req = router._build_request(az_prov, endpoint, body)
        self.assertEqual(req.get_header("Api-key"), "az-secret")
        self.assertIsNone(req.get_header("Authorization"))

        with self.assertRaises(ValueError):
            FallbackRouter(providers=[{"preset": "does-not-exist"}])

    def test_anthropic_chat_and_tools_adapter(self):
        captured = {}

        class _Resp:
            status = 200
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def read(self):
                return json.dumps({
                    "id": "msg_123",
                    "model": "claude-sonnet-4-20250514",
                    "stop_reason": "tool_use",
                    "content": [
                        {"type": "text", "text": "Checking weather."},
                        {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}},
                    ],
                    "usage": {"input_tokens": 12, "output_tokens": 8},
                }).encode("utf-8")

        def fake_urlopen(req, timeout=30):
            captured["url"] = req.full_url
            captured["x_api_key"] = req.get_header("X-api-key")
            captured["version"] = req.get_header("Anthropic-version")
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _Resp()

        router = FallbackRouter(providers=[{"preset": "anthropic", "api_key": "ant-key"}])
        tools = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get city weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        }]
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            res = router.chat(
                [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Paris weather?"}],
                tools=tools,
                tool_choice="auto",
            )
        self.assertTrue(captured["url"].endswith("/messages"))
        self.assertEqual(captured["x_api_key"], "ant-key")
        self.assertEqual(captured["version"], "2023-06-01")
        self.assertEqual(captured["body"]["system"], "Be brief.")
        self.assertEqual(captured["body"]["tools"][0]["name"], "get_weather")
        self.assertEqual(res["content"], "Checking weather.")
        self.assertEqual(res["tool_calls"][0]["function"]["name"], "get_weather")
        self.assertEqual(json.loads(res["tool_calls"][0]["function"]["arguments"]), {"city": "Paris"})
        self.assertEqual(res["usage"]["total_tokens"], 20)

    def test_anthropic_streaming_adapter(self):
        sse_lines = [
            b'data: {"choices":[{"delta":{"content":"hi"}}]}' + b"\n",
            b"data: [DONE]" + b"\n",
        ]

        class _FakeResp:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def __iter__(self):
                return iter(sse_lines)

        with patch("urllib.request.urlopen", return_value=_FakeResp()):
            chunks = list(FallbackRouter([{"name": "p1", "base_url": "http://example.test/v1", "model": "m1", "api_key": "k1"}]).chat_stream([{"role": "user", "content": "hi"}]))
        self.assertTrue(len(chunks) >= 1)

    def test_provider_presets_and_custom_headers(self):
        router = FallbackRouter(
            providers=[
                {"preset": "openrouter", "extra_headers": {"HTTP-Referer": "https://example.local"}},
                {"preset": "ollama"},
                {
                    "name": "azure-custom",
                    "base_url": "https://example.openai.azure.com/openai/deployments/gpt",
                    "model": "gpt-4o",
                    "api_key": "az-secret",
                    "auth_header": "api-key",
                    "auth_prefix": "",
                    "extra_body": {"user": "router-test"},
                },
            ],
            local_first=True,
        )
        self.assertEqual(router.providers[0]["name"], "ollama")
        self.assertEqual(router.providers[0]["base_url"], "http://127.0.0.1:11434/v1")
        or_prov = next(p for p in router.providers if p["name"] == "openrouter")
        self.assertEqual(or_prov["extra_headers"]["X-Title"], "llm-fallback-router")
        self.assertEqual(or_prov["extra_headers"]["HTTP-Referer"], "https://example.local")

        az_prov = next(p for p in router.providers if p["name"] == "azure-custom")
        endpoint, body = router._prepare_provider_payload(az_prov, {"model": "gpt-4o", "messages": []})
        self.assertEqual(endpoint, "chat/completions")
        self.assertEqual(body["user"], "router-test")
        req = router._build_request(az_prov, endpoint, body)
        self.assertEqual(req.get_header("Api-key"), "az-secret")
        self.assertIsNone(req.get_header("Authorization"))

        with self.assertRaises(ValueError):
            FallbackRouter(providers=[{"preset": "does-not-exist"}])

    def test_anthropic_chat_and_tools_adapter(self):
        captured = {}

        class _Resp:
            status = 200
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def read(self):
                return json.dumps({
                    "id": "msg_123",
                    "model": "claude-sonnet-4-20250514",
                    "stop_reason": "tool_use",
                    "content": [
                        {"type": "text", "text": "Checking weather."},
                        {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}},
                    ],
                    "usage": {"input_tokens": 12, "output_tokens": 8},
                }).encode("utf-8")

        def fake_urlopen(req, timeout=30):
            captured["url"] = req.full_url
            captured["x_api_key"] = req.get_header("X-api-key")
            captured["version"] = req.get_header("Anthropic-version")
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _Resp()

        router = FallbackRouter(providers=[{"preset": "anthropic", "api_key": "ant-key"}])
        tools = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get city weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        }]
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            res = router.chat(
                [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Paris weather?"}],
                tools=tools,
                tool_choice="auto",
            )
        self.assertTrue(captured["url"].endswith("/messages"))
        self.assertEqual(captured["x_api_key"], "ant-key")
        self.assertEqual(captured["version"], "2023-06-01")
        self.assertEqual(captured["body"]["system"], "Be brief.")
        self.assertEqual(captured["body"]["tools"][0]["name"], "get_weather")
        self.assertEqual(res["content"], "Checking weather.")
        self.assertEqual(res["tool_calls"][0]["function"]["name"], "get_weather")
        self.assertEqual(json.loads(res["tool_calls"][0]["function"]["arguments"]), {"city": "Paris"})
        self.assertEqual(res["usage"]["total_tokens"], 20)

    def test_anthropic_streaming_adapter(self):
        sse_lines = [
            b'data: {"choices":[{"delta":{"content":"hello world from stream"}}]}' + b"\n",
            b"data: [DONE]" + b"\n",
        ]

        class _FakeResp:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def __iter__(self):
                return iter(sse_lines)

        with patch("urllib.request.urlopen", return_value=_FakeResp()):
            events = list(FallbackRouter([{"name": "p1", "base_url": "http://example.test/v1", "model": "m1", "api_key": "k1"}]).chat_stream([{"role": "user", "content": "hi"}]))

        self.assertTrue(len(events) >= 1)






class TestV101Patches(unittest.TestCase):
    def test_400_does_not_cooldown_provider(self) -> None:
        providers = [
            {"name": "p1", "base_url": "http://example.test/v1", "model": "m1", "api_key": "k1"}
        ]
        router = FallbackRouter(providers, cooldown_seconds=60.0)
        http_err = urllib.error.HTTPError(
            "http://example.test/v1/chat/completions", 400, "Bad Request", {}, None
        )
        try:
            with patch.object(router, "_send_request", side_effect=http_err):
                with self.assertRaises(AllProvidersFailedError):
                    router.chat([{"role": "user", "content": "bad payload"}])
        finally:
            http_err.close()
        self.assertEqual(router._cooldowns.get("p1", 0.0), 0.0)

    def test_reload_clears_cache(self) -> None:
        cfg_path = Path("._tmp_v101_reload.json")
        try:
            cfg_data = {
                "cache_ttl_seconds": 300,
                "providers": [
                    {"name": "p1", "base_url": "http://example.test/v1", "model": "m1", "api_key": "k1"}
                ],
            }
            cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")
            router = FallbackRouter(cfg_data["providers"], cache_ttl_seconds=300)
            router.config_path = str(cfg_path)
            router._cache["sample_key"] = (9999999999.0, {"content": "stale"})
            router.reload_config()
            self.assertEqual(len(router._cache), 0)
        finally:
            if cfg_path.exists():
                cfg_path.unlink()

    def test_streaming_runs_without_resource_warning(self) -> None:
        providers = [
            {
                "name": "p1",
                "base_url": "http://example.test/v1",
                "model": "m1",
                "api_key": "k1",
                "cost_per_1k_tokens": 0.01,
            }
        ]
        router = FallbackRouter(providers)
        sse_lines = [
            b'data: {"choices":[{"delta":{"content":"hello world from stream"}}]}' + b"\n",
            b"data: [DONE]" + b"\n",
        ]

        class _FakeResp:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def __iter__(self):
                return iter(sse_lines)

        with patch("urllib.request.urlopen", return_value=_FakeResp()):
            events = list(router.chat_stream_events([{"role": "user", "content": "hi"}]))

        self.assertTrue(len(events) >= 1)
        self.assertGreater(router._stats["p1"]["total_tokens"], 0)
