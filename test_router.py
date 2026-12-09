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
            b'data: {"type":"message_start","message":{"id":"msg_s1","model":"claude-sonnet-4-20250514"}}\n',
            b'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Hello "}}\n',
            b'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Claude"}}\n',
            b'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}\n',
        ]

        class _StreamResp:
            def __enter__(self):
                return iter(sse_lines)
            def __exit__(self, *args):
                return False

        router = FallbackRouter(providers=[{"preset": "anthropic", "api_key": "ant-key"}])
        with patch("urllib.request.urlopen", return_value=_StreamResp()):
            tokens = list(router.chat_stream([{"role": "user", "content": "hi"}]))
        self.assertEqual("".join(tokens), "Hello Claude")

    def test_preferred_model_routing_and_fallback(self):
        router = FallbackRouter(
            providers=[
                {"name": "p1", "base_url": "https://a.example/v1", "model": "model-a"},
                {"name": "p2", "base_url": "https://b.example/v1", "model": "model-b"},
            ],
            local_first=False,
        )
        picked = router.select_provider(preferred_model="model-b")
        self.assertEqual(picked["name"], "p2")
        picked_auto = router.select_provider(preferred_model="auto")
        self.assertEqual(picked_auto["name"], "p1")
        fallback = router.select_provider(preferred_model="model-b", exclude={"p2"})
        self.assertEqual(fallback["name"], "p1")

    def test_sqlite_persistence_survives_restart(self):
        import os
        import tempfile

        fake_raw = {
            "choices": [{"message": {"role": "assistant", "content": "persisted reply"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
        }
        providers = [
            {"name": "cloud-a", "base_url": "https://a.example/v1", "model": "m1", "cost_per_1k_tokens": 0.5}
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = os.path.join(tmpdir, "router.db")
            with FallbackRouter(providers=providers, cache_ttl_seconds=300, db_path=db_file) as r1:
                with patch.object(r1, "_send_request", return_value=fake_raw):
                    first = r1.chat([{"role": "user", "content": "ping"}])
                self.assertFalse(first["cached"])
                self.assertEqual(r1.get_stats()["cloud-a"]["successes"], 1)

            with FallbackRouter(providers=providers, cache_ttl_seconds=300, db_path=db_file) as r2:
                self.assertEqual(r2.get_stats()["cloud-a"]["successes"], 1)
                self.assertGreater(r2.total_spend_usd(), 0.0)
                with patch.object(r2, "_send_request", side_effect=AssertionError("should hit SQLite cache")):
                    second = r2.chat([{"role": "user", "content": "ping"}])
                self.assertTrue(second["cached"])
                self.assertEqual(second["content"], "persisted reply")
                self.assertEqual(r2.total_cache_hits(), 1)

    def test_concurrent_thread_safe_requests(self):
        import concurrent.futures

        fake_raw = {
            "choices": [{"message": {"role": "assistant", "content": "ok"}}],
            "usage": {"total_tokens": 5},
        }
        router = FallbackRouter(
            providers=[{"name": "p1", "base_url": "https://a.example/v1", "model": "m1"}]
        )
        with patch.object(router, "_send_request", return_value=fake_raw):
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                futures = [
                    pool.submit(router.chat, [{"role": "user", "content": f"msg-{i}"}], use_cache=False)
                    for i in range(20)
                ]
                results = [f.result() for f in futures]
        self.assertEqual(len(results), 20)
        stats = router.get_stats()["p1"]
        self.assertEqual(stats["requests"], 20)
        self.assertEqual(stats["successes"], 20)
        self.assertEqual(stats["total_tokens"], 100)


class TestV100Upgrades(unittest.TestCase):
    def test_round_robin_strategy(self):
        router = FallbackRouter(
            providers=[
                {"name": "p1", "base_url": "https://a.example/v1", "model": "m1"},
                {"name": "p2", "base_url": "https://b.example/v1", "model": "m2"},
            ],
            local_first=False,
            strategy="round_robin",
        )
        picks = [router.select_provider()["name"] for _ in range(3)]
        self.assertEqual(picks, ["p1", "p2", "p1"])

    def test_lowest_latency_strategy(self):
        router = FallbackRouter(
            providers=[
                {"name": "slow", "base_url": "https://a.example/v1", "model": "m1"},
                {"name": "fast", "base_url": "https://b.example/v1", "model": "m2"},
            ],
            local_first=False,
            strategy="lowest_latency",
        )
        router.mark_success("slow", latency_ms=420.0)
        router.mark_success("fast", latency_ms=45.0)
        self.assertEqual(router.select_provider()["name"], "fast")

    def test_lowest_cost_strategy_and_validation(self):
        router = FallbackRouter(
            providers=[
                {"name": "expensive", "base_url": "https://a.example/v1", "model": "m1", "cost_per_1k_input": 0.03, "cost_per_1k_output": 0.06},
                {"name": "cheap", "base_url": "https://b.example/v1", "model": "m2", "cost_per_1k_input": 0.001, "cost_per_1k_output": 0.002},
            ],
            local_first=False,
            strategy="lowest_cost",
        )
        self.assertEqual(router.select_provider()["name"], "cheap")
        with self.assertRaises(ValueError):
            FallbackRouter(providers=[], strategy="invalid_mode")

    def test_recent_logs_recording(self):
        fake_raw = {
            "choices": [{"message": {"role": "assistant", "content": "logged"}}],
            "usage": {"total_tokens": 12},
        }
        router = FallbackRouter(
            providers=[{"name": "p1", "base_url": "https://a.example/v1", "model": "m1"}],
            cache_ttl_seconds=60,
        )
        with patch.object(router, "_send_request", return_value=fake_raw):
            router.chat([{"role": "user", "content": "hello"}])
            router.chat([{"role": "user", "content": "hello"}])
        logs = router.get_recent_logs()
        self.assertEqual(len(logs), 2)
        self.assertEqual(logs[0]["status"], "cached")
        self.assertEqual(logs[1]["status"], "ok")
        self.assertEqual(logs[1]["tokens"], 12)

    def test_hot_reload_config(self):
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = os.path.join(tmpdir, "cfg.json")
            cfg1 = {
                "strategy": "priority",
                "local_first": False,
                "providers": [{"name": "p1", "base_url": "https://a.example/v1", "model": "m1"}],
            }
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(cfg1, f)
            router = FallbackRouter.from_config(cfg_path)
            self.assertEqual(len(router.providers), 1)

            cfg2 = {
                "strategy": "lowest_cost",
                "local_first": False,
                "providers": [
                    {"name": "p1", "base_url": "https://a.example/v1", "model": "m1"},
                    {"name": "p2", "base_url": "https://b.example/v1", "model": "m2"},
                ],
            }
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(cfg2, f)
            info = router.reload_config()
            self.assertTrue(info["reloaded"])
            self.assertEqual(info["providers"], 2)
            self.assertEqual(router.strategy, "lowest_cost")

    def test_proxy_dashboard_and_logs_endpoints(self):
        import threading
        import urllib.request
        from proxy import create_server

        router = FallbackRouter(
            providers=[{"name": "p1", "base_url": "https://a.example/v1", "model": "m1"}]
        )
        server = create_server(router, host="127.0.0.1", port=0, quiet=True)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/dashboard", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                html = resp.read().decode("utf-8")
                self.assertIn("llm-fallback-router", html)
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/logs", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertIn("logs", data)
        finally:
            server.shutdown()
            server.server_close()
            t.join(timeout=2)

    def test_proxy_bearer_auth_and_reload(self):
        import os
        import tempfile
        import threading
        import urllib.error
        import urllib.request
        from proxy import create_server

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = os.path.join(tmpdir, "cfg.json")
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(
                    {"providers": [{"name": "p1", "base_url": "https://a.example/v1", "model": "m1"}]},
                    f,
                )
            router = FallbackRouter.from_config(cfg_path)
            server = create_server(router, host="127.0.0.1", port=0, quiet=True, api_key="top-secret")
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/dashboard", timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    resp.read()

                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/stats", timeout=5)
                    self.fail("Expected HTTP 401 without API key")
                except urllib.error.HTTPError as exc:
                    self.assertEqual(exc.code, 401)
                    exc.read()
                    exc.close()

                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/stats",
                    headers={"Authorization": "Bearer top-secret"},
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    body = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(body["strategy"], "priority")

                reload_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/admin/reload",
                    data=b"",
                    headers={"X-API-Key": "top-secret"},
                    method="POST",
                )
                with urllib.request.urlopen(reload_req, timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    rbody = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(rbody["reloaded"])
            finally:
                server.shutdown()
                server.server_close()
                t.join(timeout=2)

    def test_cli_init_config_generator(self):
        from cli import generate_init_config

        detected = generate_init_config(
            env={"GROQ_API_KEY": "gsk_test", "ANTHROPIC_API_KEY": "sk_test"},
            probe_local=False,
        )
        presets = [p["preset"] for p in detected["providers"]]
        self.assertEqual(presets, ["anthropic", "groq"])

        fallback = generate_init_config(env={}, probe_local=False)
        self.assertEqual([p["preset"] for p in fallback["providers"]], ["ollama", "openrouter", "groq"])


if __name__ == "__main__":
    unittest.main()
