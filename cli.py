import argparse
import json
import os
import socket
import sys
from typing import Any, Dict, List, Optional

from providers import PROVIDER_PRESETS, list_presets
from proxy import serve
from router import VALID_STRATEGIES, AllProvidersFailedError, FallbackRouter, __version__


_LOCAL_PORTS = (
    ("ollama", 11434),
    ("lmstudio", 1234),
    ("vllm", 8000),
    ("llamacpp", 8080),
)


def _probe_port(host: str, port: int, timeout: float = 0.2) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def generate_init_config(
    env: Optional[Dict[str, str]] = None,
    probe_local: bool = True,
) -> Dict[str, Any]:
    """Auto-detect local LLM servers and active provider API keys into a starter config."""
    environ = env if env is not None else dict(os.environ)
    providers: List[Dict[str, Any]] = []

    if probe_local:
        for preset_name, port in _LOCAL_PORTS:
            if _probe_port("127.0.0.1", port):
                providers.append({"preset": preset_name})

    for preset_name in sorted(PROVIDER_PRESETS):
        cfg = PROVIDER_PRESETS[preset_name]
        env_var = cfg.get("api_key_env")
        if env_var and environ.get(env_var):
            providers.append({"preset": preset_name})

    if not providers:
        providers = [
            {"preset": "ollama"},
            {"preset": "openrouter"},
            {"preset": "groq"},
        ]

    return {
        "strategy": "priority",
        "cooldown_seconds": 60,
        "max_cooldown_seconds": 600,
        "local_first": True,
        "default_timeout": 30,
        "cache_ttl_seconds": 300,
        "max_budget_usd": 1.0,
        "providers": providers,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-router",
        description="Zero-dependency LLM router, local OpenAI proxy, live dashboard, and benchmark CLI.",
        epilog="-- Phoenix who?",
    )
    parser.add_argument(
        "prompt",
        nargs="?",
        help="Prompt text to send (also supports piped stdin, e.g. `cat log | llm-router 'Explain'`).",
    )
    parser.add_argument(
        "-c",
        "--config",
        default="config.example.json",
        help="Path to JSON config file (default: config.example.json).",
    )
    parser.add_argument(
        "--init",
        action="store_true",
        help="Auto-detect local servers and active API keys and generate a starter config.",
    )
    parser.add_argument(
        "--strategy",
        choices=VALID_STRATEGIES,
        default=None,
        help="Override routing strategy (priority, round_robin, lowest_latency, lowest_cost).",
    )
    parser.add_argument(
        "--db",
        default=None,
        help="Optional SQLite database path to persist stats and response cache across restarts.",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Optional Bearer/X-API-Key token required by --serve (or set LLM_ROUTER_API_KEY).",
    )
    parser.add_argument(
        "--list-presets",
        action="store_true",
        help="List all built-in provider presets and exit.",
    )
    parser.add_argument(
        "-s",
        "--system",
        default="You are a helpful, concise assistant.",
        help="Optional system prompt.",
    )
    parser.add_argument(
        "-t",
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature (default: 0.7).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Optional max output tokens.",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Stream tokens live as they arrive.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Bypass response cache for this request.",
    )
    parser.add_argument(
        "--health",
        action="store_true",
        help="Check reachability and latency of all configured providers.",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Benchmark latency and tokens/sec across every configured provider.",
    )
    parser.add_argument(
        "--chat",
        action="store_true",
        help="Start an interactive multi-turn terminal chat session.",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Start a drop-in local OpenAI-compatible HTTP proxy server and live dashboard.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Proxy bind host when using --serve (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8787,
        help="Proxy bind port when using --serve (default: 8787).",
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def _print_presets() -> None:
    print(f"{'PRESET':<13} {'FORMAT':<10} {'API KEY ENV':<20} {'DEFAULT MODEL'}")
    print("-" * 74)
    for p in list_presets():
        env = p["api_key_env"] or "(local/none)"
        print(f"{p['preset']:<13} {p['api_format']:<10} {env:<20} {p['default_model']}")


def _print_health(router: FallbackRouter) -> None:
    print("Checking provider health...\n")
    results = router.health_check()
    for name, status in results.items():
        if status.get("ok"):
            print(f"  [OK]   {name:<20} {status['latency_ms']:>8.1f} ms")
        else:
            print(f"  [FAIL] {name:<20} {status.get('error', 'unreachable')}")


def _print_stats(router: FallbackRouter) -> None:
    stats = router.get_stats()
    print(f"\nStrategy: {router.strategy}")
    print(f"{'PROVIDER':<20} {'REQ':>4} {'OK':>4} {'FAIL':>4} {'HITS':>5} {'AVG MS':>9} {'TOKENS':>8} {'COOLDOWN':>9}")
    print("-" * 72)
    for name, s in stats.items():
        cd = f"{s['cooldown_remaining_s']}s" if s["cooldown_remaining_s"] > 0 else "ready"
        print(
            f"{name:<20} {s['requests']:>4} {s['successes']:>4} {s['failures']:>4} "
            f"{s['cache_hits']:>5} {s['avg_latency_ms']:>9.1f} {s['total_tokens']:>8} {cd:>9}"
        )
    print(f"\nEstimated session spend: ${router.total_spend_usd():.6f} | Cache hits: {router.total_cache_hits()}\n")


def _run_benchmark(router: FallbackRouter) -> int:
    print("Benchmarking all configured providers...\n")
    results = router.benchmark()
    print(f"{'PROVIDER':<20} {'STATUS':<8} {'LATENCY':>10} {'SPEED':>12}  MODEL")
    print("-" * 74)
    any_ok = False
    for r in results:
        if r["ok"]:
            any_ok = True
            print(
                f"{r['provider']:<20} {'OK':<8} {r['latency_ms']:>8.1f}ms "
                f"{r['tokens_per_sec']:>8.1f} t/s  {r['model']}"
            )
        else:
            print(
                f"{r['provider']:<20} {'FAIL':<8} {r['latency_ms']:>8.1f}ms "
                f"{'--':>12}  {r['model']} ({r.get('error', 'error')})"
            )
    return 0 if any_ok else 2


def _run_chat_repl(
    router: FallbackRouter,
    system_prompt: str,
    temperature: float,
    max_tokens: Optional[int],
    stream: bool,
) -> int:
    messages = [{"role": "system", "content": system_prompt}]
    print(f"llm-router v{__version__} interactive chat - type /help for commands, /exit to quit.\n")

    while True:
        try:
            user_input = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            return 0

        if not user_input:
            continue

        cmd = user_input.lower()
        if cmd in ("/exit", "/quit"):
            print("Bye.")
            return 0
        if cmd == "/help":
            print("Commands: /stats  /health  /reload  /clear  /reset  /exit\n")
            continue
        if cmd == "/clear":
            messages = [{"role": "system", "content": system_prompt}]
            print("Conversation history cleared.\n")
            continue
        if cmd == "/reset":
            router.reset_cooldowns()
            router.clear_cache()
            print("Provider cooldowns and cache reset.\n")
            continue
        if cmd == "/reload":
            try:
                info = router.reload_config()
                print(f"Reloaded config ({info['providers']} providers, strategy={info['strategy']}).\n")
            except Exception as exc:
                print(f"Reload error: {exc}\n", file=sys.stderr)
            continue
        if cmd == "/stats":
            _print_stats(router)
            continue
        if cmd == "/health":
            _print_health(router)
            print()
            continue

        messages.append({"role": "user", "content": user_input})
        try:
            if stream:
                print("ai>  ", end="", flush=True)
                chunks: List[str] = []
                for token in router.chat_stream(
                    messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                ):
                    chunks.append(token)
                    print(token, end="", flush=True)
                print("\n")
                messages.append({"role": "assistant", "content": "".join(chunks)})
            else:
                result = router.chat(
                    messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                reply = result["content"]
                tag = "cached" if result.get("cached") else f"{result['latency_ms']} ms"
                print(f"ai>  {reply}")
                print(f"     [{result['provider']} | {result['model']} | {tag}]\n")
                messages.append({"role": "assistant", "content": reply})
        except AllProvidersFailedError as exc:
            messages.pop()
            print(f"Error: {exc}\n", file=sys.stderr)


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_presets:
        _print_presets()
        return 0

    if args.init:
        target = args.config if args.config != "config.example.json" else "router.local.json"
        cfg = generate_init_config(probe_local=True)
        with open(target, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
            f.write("\n")
        names = [p.get("preset") or p.get("name", "provider") for p in cfg["providers"]]
        print(f"Wrote starter config to {target} with {len(names)} provider(s): {', '.join(names)}")
        print(f"Next: llm-router --serve -c {target}")
        return 0

    try:
        router = FallbackRouter.from_config(
            args.config,
            db_path=args.db,
            strategy=args.strategy,
        )
    except FileNotFoundError:
        print(f"Error: Config file not found: {args.config}", file=sys.stderr)
        return 1

    try:
        if args.serve:
            proxy_key = args.api_key or os.environ.get("LLM_ROUTER_API_KEY")
            serve(router, host=args.host, port=args.port, api_key=proxy_key)
            return 0

        if args.health:
            _print_health(router)
            return 0

        if args.benchmark:
            return _run_benchmark(router)

        if args.chat:
            return _run_chat_repl(
                router,
                system_prompt=args.system,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                stream=args.stream,
            )

        prompt = args.prompt
        if not sys.stdin.isatty():
            piped = sys.stdin.read().strip()
            if piped:
                prompt = f"{prompt}\n\n{piped}" if prompt else piped

        if not prompt:
            parser.print_help()
            return 1

        messages = [
            {"role": "system", "content": args.system},
            {"role": "user", "content": prompt},
        ]

        try:
            if args.stream:
                for token in router.chat_stream(
                    messages,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                ):
                    print(token, end="", flush=True)
                print()
            else:
                result = router.chat(
                    messages,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    use_cache=not args.no_cache,
                )
                print(result["content"])
                tag = "cached" if result.get("cached") else f"{result['latency_ms']} ms"
                print(
                    f"\n--- [{result['provider']} | {result['model']} | {tag}] ---",
                    file=sys.stderr,
                )
            return 0
        except AllProvidersFailedError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
    finally:
        router.close()


if __name__ == "__main__":
    raise SystemExit(main())