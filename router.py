import time
from typing import Dict, List, Optional


class FallbackRouter:
    """Routes LLM requests across prioritized endpoints with automatic cooldowns."""

    def __init__(self, providers: List[Dict[str, str]], cooldown_seconds: int = 60):
        self.providers = providers
        self.cooldown_seconds = cooldown_seconds
        self._cooldowns: Dict[str, float] = {}

    def mark_failed(self, provider_name: str) -> None:
        """Put a rate-limited or failing provider on temporary cooldown."""
        self._cooldowns[provider_name] = time.time() + self.cooldown_seconds

    def is_available(self, provider_name: str) -> bool:
        """Check whether a provider is currently outside its cooldown window."""
        expiry = self._cooldowns.get(provider_name, 0)
        return time.time() >= expiry

    def select_provider(self) -> Optional[Dict[str, str]]:
        """Return the highest-priority available provider."""
        for provider in self.providers:
            if self.is_available(provider["name"]):
                return provider
        return None
