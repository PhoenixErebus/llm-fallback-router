# llm-fallback-router

[![Tests](https://github.com/PhoenixErebus/llm-fallback-router/actions/workflows/tests.yml/badge.svg)](https://github.com/PhoenixErebus/llm-fallback-router/actions/workflows/tests.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)
![Dependencies: Zero](https://img.shields.io/badge/dependencies-zero-brightgreen.svg)

A lightweight, **zero-dependency** Python LLM router, drop-in local OpenAI-compatible proxy server, and terminal CLI. Automatically fails over across local inference servers and cloud providers (OpenRouter, NVIDIA NIM, Groq, etc.) whenever rate limits (`429`), timeouts, budget limits, or `5xx` errors hit.

## Architecture

```mermaid
flowchart LR
    A[IDE / App / CLI] --> B[llm-fallback-router]
    B --> C{Cache Hit?}
    C -- Yes --> R[Instant Response]
    C -- No --> D[Local LLM]
    D -- OK --> R
    D -- 429 / 5xx / Timeout --> E[Retry-After & Backoff]
    E --> F[Cloud Fallbacks<br/>OpenRouter / NIM / Groq]
    F -- Fits Context & Budget --> R
```

## Key Features
- **Zero External Dependencies:** Built strictly on Python's standard library (`urllib`, `http.server`, `json`, `argparse`).
- **Drop-In Local OpenAI Proxy (`--serve`):** Point any OpenAI-compatible SDK, chat GUI, or IDE extension (Cline, Continue, Cherry Studio) to `http://127.0.0.1:8787/v1` for instant failover without rewriting code.
- **Smart `Retry-After` & Exponential Backoff:** Honors exact HTTP `429` `Retry-After` headers (seconds or HTTP-date) and falls back to exponential cooldowns when headers aren't provided.
- **In-Memory TTL Response Cache:** Caches identical requests to preserve free-tier quotas and eliminate redundant latency (`X-Router-Cache: HIT/MISS`).
- **Cost Tracking & Budget Guardrails:** Tracks estimated spend per provider and automatically skips paid models once `max_budget_usd` is reached.
- **Local-First & Context-Aware Routing:** Prioritizes `localhost` models and skips small-context providers when prompts exceed `max_context`.
- **Interactive Chat, Piping & Live Benchmarks:** Includes a multi-turn terminal REPL (`--chat`), stdin piping (`git diff | llm-router ...`), and a side-by-side latency/tokens-per-sec benchmark tool (`--benchmark`).

## Installation

```bash
git clone [https://github.com/PhoenixErebus/llm-fallback-router.git](https://github.com/PhoenixErebus/llm-fallback-router.git)
cd llm-fallback-router
pip install .
```

## 1. Local OpenAI Proxy Server

Start the multi-threaded proxy server:

```bash
llm-router --serve -c config.example.json --port 8787
```

Point any OpenAI-compatible client to `http://127.0.0.1:8787/v1` (use `auto` as the model name and any dummy API key):

```python
from openai import OpenAI

client = OpenAI(base_url="[http://127.0.0.1:8787/v1](http://127.0.0.1:8787/v1)", api_key="local-router")
resp = client.chat.completions.create(
    model="auto",
    messages=[{"role": "user", "content": "Explain exponential backoff in one sentence."}],
)
print(resp.choices[0].message.content)
```

### Proxy Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/v1/chat/completions` | OpenAI-compatible chat completions (JSON + live SSE streaming) |
| `GET` | `/v1/models` | Lists `auto` plus all configured backend models |
| `GET` | `/stats` | Live JSON telemetry: requests, failures, avg latency, cache hits, spend |
| `GET` | `/health` | Pings every provider's `/models` endpoint |
| `POST` | `/admin/reset` | Clears all active provider cooldowns and cached responses |

## 2. CLI, Interactive Chat & Benchmarks

```bash
# Single prompt (with optional live token streaming)
llm-router "Summarize the CAP theorem" --stream

# Pipe files, logs, or git diffs straight into the router
git diff | llm-router "Write a concise conventional commit message for these changes"

# Interactive multi-turn terminal chat (supports /stats, /health, /clear, /reset, /exit)
llm-router --chat --stream

# Benchmark latency and tokens/sec across all configured providers
llm-router --benchmark -c config.example.json

# Check reachability of all endpoints
llm-router --health -c config.example.json
```

Set your provider API keys as environment variables before calling cloud endpoints:

```bash
export OPENROUTER_API_KEY="your-key"
export NVIDIA_API_KEY="your-key"
export GROQ_API_KEY="your-key"
```

## 3. Python Library Usage

```python
from router import FallbackRouter

router = FallbackRouter.from_config("config.example.json")

# Standard completion with caching, budget guardrails, and automatic fallback
response = router.chat([
    {"role": "user", "content": "Explain exponential backoff in two sentences."}
])
print(f"[{response['provider']} | {response['latency_ms']} ms | cached={response['cached']}]")
print(response["content"])

# Live token streaming
for chunk in router.chat_stream([{"role": "user", "content": "Write a haiku about Python."}]):
    print(chunk, end="", flush=True)

# Inspect live telemetry and estimated spend
print("\n", router.get_stats())
```

## Running Tests

```bash
python -m unittest discover -v
```

## Roadmap
- [x] Core fallback loop and provider schema (`v0.1`)
- [x] Zero-dependency HTTP execution, exponential backoff, context-aware routing, SSE streaming, CLI, and GitHub Actions CI (`v0.2`)
- [x] Local OpenAI-compatible HTTP proxy server, `Retry-After` parsing, TTL response cache, USD budget caps, interactive chat REPL, stdin piping, and provider benchmarking (`v0.3`)
- [ ] Optional async client (`httpx` extra)
- [ ] Weighted & latency-based dynamic routing
- [ ] PyPI package release

## Contributing
Issues, bug reports, and pull requests are welcome. Licensed under the [MIT License](LICENSE).

---

<p align="center"><i>— Phoenix who?</i></p>
