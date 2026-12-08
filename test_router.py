import time
import unittest
from router import FallbackRouter


class TestFallbackRouter(unittest.TestCase):
    def setUp(self):
        self.providers = [
            {"name": "local-llm", "base_url": "http://localhost:8080/v1", "model": "qwen-local"},
            {"name": "cloud-backup", "base_url": "https://api.example.com/v1", "model": "llama-3"},
        ]

    def test_selects_highest_priority_by_default(self):
        router = FallbackRouter(self.providers)
        selected = router.select_provider()
        self.assertEqual(selected["name"], "local-llm")

    def test_falls_back_when_primary_fails(self):
        router = FallbackRouter(self.providers, cooldown_seconds=60)
        router.mark_failed("local-llm")
        selected = router.select_provider()
        self.assertEqual(selected["name"], "cloud-backup")

    def test_returns_none_when_all_providers_on_cooldown(self):
        router = FallbackRouter(self.providers, cooldown_seconds=60)
        router.mark_failed("local-llm")
        router.mark_failed("cloud-backup")
        self.assertIsNone(router.select_provider())

    def test_provider_recovers_after_cooldown(self):
        router = FallbackRouter(self.providers, cooldown_seconds=1)
        router.mark_failed("local-llm")
        self.assertFalse(router.is_available("local-llm"))
        time.sleep(1.1)
        self.assertTrue(router.is_available("local-llm"))


if __name__ == "__main__":
    unittest.main()
