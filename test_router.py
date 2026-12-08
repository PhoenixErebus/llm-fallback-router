import json
import os
import tempfile
import time
import unittest
import urllib.error
from unittest.mock import patch

from router import AllProvidersFailedError, FallbackRouter


class TestFallbackRouter(unittest.TestCase):
    def setUp(self):
        self.providers = [
            {
                "name": "cloud-large",
                "base_url": "https://api.example.com/v1",
                "model": "llama-70b",
                "max_context": 128000,
            },
            {
                "name": "local-small",
                "base_url": "http://localhost:8080/v1",
                "model": "qwen-local",
                "max_context": 4096,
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

    def test_provider_recovers_after_cooldown(self):
        router = FallbackRouter(self.providers, cooldown_seconds=1)
        router.mark_failed("local-small")
        self.assertFalse(router.is_available("local-small"))
        time.sleep(1.1)
        self.assertTrue(router.is_available("local-small"))

    def test_chat_falls_back_on_http_429(self):
        router = FallbackRouter(self.providers, local_first=True)
        rate_limit_error = urllib.error.HTTPError(
            "http://localhost:8080/v1/chat/completions",
            429,
            "Too Many Requests",
            {},
            None,
        )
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
        self.assertFalse(router.is_available("local-small"))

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

    def test_loads_from_json_config(self):
        cfg = {
            "cooldown_seconds": 45,
            "local_first": False,
            "providers": self.providers,
        }
        fd, path = tempfile.mkstemp(suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(cfg, f)
            router = FallbackRouter.from_config(path)
            self.assertEqual(router.cooldown_seconds, 45)
            self.assertEqual(router.select_provider()["name"], "cloud-large")
        finally:
            os.unlink(path)


if __name__ == "__main__":
    unittest.main()
