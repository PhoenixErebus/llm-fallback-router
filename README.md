# llm-fallback-router

A lightweight, zero-bloat Python router for automatically falling back across multiple OpenAI-compatible LLM endpoints (local servers, OpenRouter, Groq, NVIDIA NIM, etc.) when rate limits, timeouts, or 5xx errors occur.

## Why This Exists
Developers running hybrid local + cloud workflows often juggle multiple free-tier APIs and local inference servers. Heavy orchestration frameworks add unnecessary overhead when all you need is a reliable, drop-in fallback chain.

## Architecture (In Progress)
- **Provider Registry:** Simple JSON/YAML config for prioritized endpoints and API keys.
- **Health & Rate-Limit Tracking:** Temporary cooldowns for providers returning `429` or `503` responses.
- **Local-First Mode:** Prefer local inference (e.g., `localhost` OpenAI-compatible servers) with automatic cloud fallback for large context windows.

## Roadmap
- [x] Core fallback loop and provider schema (`v0.1-alpha`)
- [ ] Async request handling (`httpx`)
- [ ] Streaming response support (SSE)
- [ ] Token usage & latency logging per provider
- [ ] PyPI package release

## Quick Start (Alpha)
```python
from router import FallbackRouter

providers = [
    {"name": "local-llm", "base_url": "http://localhost:8080/v1", "model": "qwen-local"},
    {"name": "cloud-backup", "base_url": "[https://api.example.com/v1](https://api.example.com/v1)", "model": "llama-3"},
]

router = FallbackRouter(providers)
print(router.select_provider())
