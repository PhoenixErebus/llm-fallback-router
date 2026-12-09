# llm-fallback-router

[![Tests](https://github.com/PhoenixErebus/llm-fallback-router/actions/workflows/tests.yml/badge.svg)](https://github.com/PhoenixErebus/llm-fallback-router/actions/workflows/tests.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
[![PyPI](https://img.shields.io/pypi/v/llm-fallback-router)](https://pypi.org/project/llm-fallback-router/)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)
![Dependencies: Zero](https://img.shields.io/badge/dependencies-zero-brightgreen.svg)

A **zero-dependency** Python LLM router, drop-in local OpenAI-compatible proxy server, live web telemetry dashboard, and terminal CLI. Automatically routes and fails over across local inference servers and 16+ cloud providers (OpenAI, Anthropic Claude, Groq, OpenRouter, NVIDIA NIM, Gemini, DeepSeek, Cerebras, Ollama, LM Studio, and any custom OpenAI endpoint) when rate limits (`429`), timeouts, budget caps, or `5xx` errors hit.
## Live Telemetry Dashboard

<img width="1524" height="980" alt="llm-fallback-router1" src="https://github.com/user-attachments/assets/b32a4fcb-645f-4713-ae39-27b98d206efe" />
<img width="1244" height="720" alt="llm-fallback-router2" src="https://github.com/user-attachments/assets/f25dab4e-3028-48b3-ad82-76bb6d77606e" />

## Architecture

```text
IDE / Agent / App / CLI
          │
          ▼
┌─────────────────────────┐     ┌────────────────────────────┐
│ llm-fallback-router     │────▶│ Live Dashboard (/dashboard)│
│ Proxy                   │     └────────────────────────────┘
└───────────┬─────────────┘
            ▼
   ┌───────────────────┐  Yes   ┌──────────────────┐
   │ Cache Hit?        │───────▶│ Instant Response │◀──────┐
   │ (Memory / SQLite) │        └──────────────────┘       │
   └────────┬──────────┘                                   │
            │ No                                           │ OK
┌───────────────────────────────┐                          │
│ Strategy Engine               │◀──────────────┐          │
│ priority | round_robin        │               │          │
│ lowest_latency | lowest_cost  │               │          │
└───────────────┬───────────────┘               │          │
                ▼                               │          │
┌───────────────────────────────┐               │          │
│ Local & Cloud Providers       │───────────────┼──────────┘
│ (OpenAI + Anthropic Adapters) │               │
└───────────────┬───────────────┘               │
                │ 429 / 5xx / Timeout           │
                ▼                               │
    ┌───────────────────────┐                   │
    │ Retry-After & Backoff │───────────────────┘
    └───────────────────────┘
```

## Key Features
- **Zero External Dependencies:** Pure Python standard library (`urllib`, `http.server`, `sqlite3`, `threading`, `json`, `argparse`).
- **16 Built-In Provider Presets & Universal Custom Auth:** Configure `openai`, `anthropic`, `groq`, `openrouter`, `nvidia`, `cerebras`, `gemini`, `deepseek`, `mistral`, `together`, `fireworks`, `xai`, `ollama`, `lmstudio`, `vllm`, or `llamacpp` in two lines—or plug in any custom endpoint with `extra_headers`, `extra_body`, and `auth_header`.
- **Native Anthropic `/v1/messages` Adapter:** Translates OpenAI chat, function/tool calling, and SSE streams to Anthropic's native schema automatically.
- **4 Routing Strategies & Smart Model Selection:** Choose `priority`, `round_robin`, `lowest_latency`, or `lowest_cost`. Send `"model": "auto"` for automatic routing or target a specific model/provider name with automatic fallback.
- **Built-In Live Web Dashboard (`/dashboard`):** Zero-dependency dark-mode UI displaying real-time spend, cache hits, per-provider cooldowns/latency, recent request logs, hot config reload, and one-click reset.
- **Optional SQLite Persistence (`--db`):** Keep spend tracking, provider stats, and TTL response cache across restarts using built-in `sqlite3`.
- **Production Proxy Controls:** Multi-threaded `ThreadingHTTPServer` protected by `threading.RLock()`, full `tools` / `response_format` passthrough, optional Bearer / `X-API-Key` proxy authentication (`--api-key`), and hot config reload (`POST /admin/reload`).
- **Zero-Friction Onboarding (`--init`):** Auto-detects running local servers and active API keys in your environment to generate a ready config file.

## Installation

```bash
pip install llm-fallback-router
```

Or install from source:

```bash
git clone https://github.com/PhoenixErebus/llm-fallback-router.git
cd llm-fallback-router
pip install .
```

## Quick Start

```bash
# 1. Auto-detect local servers & active API keys into router.local.json
llm-router --init

# 2. Start the local OpenAI proxy + live dashboard with persistent SQLite stats
llm-router --serve -c router.local.json --db router.db --port 8787
```

Open **`http://127.0.0.1:8787/dashboard`** in your browser to monitor live requests, latency, and spend.

## Connect Your Apps & SDKs

### OpenAI Python SDK
```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8787/v1", api_key="local-router")
resp = client.chat.completions.create(
    model="auto",  # or pass a specific configured model/provider name
    messages=[{"role": "user", "content": "Explain exponential backoff in one sentence."}],
)
print(resp.choices[0].message.content)
```

### Coding Agents & Desktop Clients (Cline, Continue, Cherry Studio)
- **API Provider:** OpenAI Compatible
- **Base URL:** `http://127.0.0.1:8787/v1`
- **API Key:** `local-router` *(or the token you passed to `--api-key` / `LLM_ROUTER_API_KEY`)*
- **Model ID:** `auto` *(or select any model listed at `/v1/models`)*

## Proxy Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/dashboard` | Built-in live telemetry dashboard (HTML/JS, zero external assets) |
| `POST` | `/v1/chat/completions` | OpenAI-compatible chat completions (JSON, SSE streaming, tools, JSON mode) |
| `GET` | `/v1/models` | Lists `auto` plus all configured backend models |
| `GET` | `/stats` | Live JSON telemetry: strategy, spend, cache hits, per-provider metrics |
| `GET` | `/logs` | Recent request history ring buffer (timestamps, status, latency, errors) |
| `GET` | `/health` | Pings every provider's `/models` endpoint |
| `POST` | `/admin/reload` | Hot-reloads config file without restarting the proxy |
| `POST` | `/admin/reset` | Clears all active provider cooldowns and cached responses |

## CLI Reference

```bash
# List all 16 built-in provider presets
llm-router --list-presets

# Run proxy with latency-based routing and Bearer auth protection
llm-router --serve -c router.local.json --strategy lowest_latency --api-key my-secret --db router.db

# Single prompt (with live token streaming) or piped stdin
llm-router "Summarize the CAP theorem" --stream
git diff | llm-router "Write a concise conventional commit message"

# Interactive multi-turn terminal chat (/stats, /health, /reload, /clear, /reset, /exit)
llm-router --chat --stream

# Benchmark latency and tokens/sec across every configured provider
llm-router --benchmark -c router.local.json
```

## Python Library Usage

```python
from router import FallbackRouter

with FallbackRouter.from_config("config.example.json", db_path="router.db") as router:
    res = router.chat([{"role": "user", "content": "Write a haiku about Python."}])
    print(f"[{res['provider']} | {res['latency_ms']} ms | cached={res['cached']}]")
    print(res["content"])
```

## Running Tests

```bash
python -W error::ResourceWarning -m unittest discover -v
```

## Release History
- `v0.1` — Core fallback loop and provider schema
- `v0.2` — Zero-dependency HTTP execution, exponential backoff, context routing, SSE streaming, CLI, and CI
- `v0.3` — Local OpenAI proxy, `Retry-After`, TTL cache, USD budget caps, chat REPL, piping, and benchmarks
- `v0.4` — Full `tools` / `tool_choice` / `response_format` passthrough and per-provider cache telemetry
- `v0.5` — 16 provider presets, native Anthropic `/v1/messages` adapter, thread safety (`RLock`), model routing, and SQLite persistence
- `v1.0` — Dynamic routing strategies (`round_robin`, `lowest_latency`, `lowest_cost`), live web dashboard (`/dashboard`), request logs (`/logs`), Bearer proxy auth, hot reload (`/admin/reload`), and `--init` auto-config

## Contributing
Issues, bug reports, and pull requests are welcome. Licensed under the [MIT License](LICENSE).

---

<p align="center"><i>— Phoenix who?</i></p>
