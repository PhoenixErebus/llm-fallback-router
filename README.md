# llm-fallback-router

[![Tests](https://github.com/PhoenixErebus/llm-fallback-router/actions/workflows/tests.yml/badge.svg)](https://github.com/PhoenixErebus/llm-fallback-router/actions/workflows/tests.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)
![Dependencies: Zero](https://img.shields.io/badge/dependencies-zero-brightgreen.svg)

A lightweight, **zero-dependency** Python router and CLI for automatically falling back across OpenAI-compatible LLM endpoints (local servers, OpenRouter, NVIDIA NIM, Groq, etc.) when rate limits (`429`), timeouts, or `5xx` errors occur.

## Features
- **Zero External Dependencies:** Built purely on Python's standard library (`urllib`, `json`, `argparse`).
- **Automatic Rate-Limit & Error Fallback:** Seamlessly fails over across prioritized providers on HTTP `429`, `5xx`, or network timeouts.
- **Exponential Backoff Cooldowns:** Temporarily benches failing providers with increasing cooldowns, resetting immediately on recovery.
- **Local-First & Context-Aware Routing:** Prioritizes `localhost` inference servers and automatically skips small-context models when prompts exceed `max_context`.
- **Live SSE Streaming:** Real-time token streaming via `chat_stream()` with automatic fallback before the stream begins.
- **Health Checks & Telemetry:** Built-in `/models` endpoint pinging (`health_check()`) plus per-provider request, token, and average latency tracking (`get_stats()`).
- **Ready-to-Use CLI:** Run prompts, stream outputs, or test endpoint health straight from the terminal.

## Installation
Clone the repo and install locally with `pip`:

```bash
git clone [https://github.com/PhoenixErebus/llm-fallback-router.git](https://github.com/PhoenixErebus/llm-fallback-router.git)
cd llm-fallback-router
pip install .
```

## Quick Start (Python)

```python
from router import FallbackRouter

router = FallbackRouter.from_config("config.example.json")

# Standard chat completion with automatic fallback
response = router.chat([
    {"role": "user", "content": "Explain exponential backoff in two sentences."}
])
print(f"[{response['provider']} | {response['latency_ms']} ms]")
print(response["content"])

# Live token streaming
for chunk in router.chat_stream([{"role": "user", "content": "Write a haiku about Python."}]):
    print(chunk, end="", flush=True)

# Inspect live latency & token telemetry
print("\n", router.get_stats())
```

## CLI Usage

```bash
# Send a prompt using your config file
llm-router "Summarize the CAP theorem" -c config.example.json

# Stream tokens live
llm-router "Write a quick Python script to sort a JSON file" --stream

# Ping all configured local and cloud endpoints
llm-router --health -c config.example.json
```

Set your provider API keys as environment variables before calling cloud endpoints:

```bash
export OPENROUTER_API_KEY="your-key"
export NVIDIA_API_KEY="your-key"
export GROQ_API_KEY="your-key"
```

## Running Tests

```bash
python -m unittest discover -v
```

## Roadmap
- [x] Core fallback loop and provider schema (`v0.1`)
- [x] Zero-dependency HTTP execution, exponential backoff, context-aware routing, SSE streaming, CLI, and GitHub Actions CI (`v0.2`)
- [ ] Async client (`httpx` optional extra)
- [ ] Per-model cost estimation and daily budget caps
- [ ] PyPI package release




<p align="center"><i>— Phoenix who?</i></p>

## Contributing
Issues, bug reports, and pull requests are welcome. Licensed under the [MIT License](LICENSE).
