import argparse
import sys

from router import AllProvidersFailedError, FallbackRouter


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-router",
        description="Route LLM prompts across local and cloud endpoints with automatic fallback.",
    )
    parser.add_argument(
        "prompt",
        nargs="?",
        help="Prompt text to send to the router.",
    )
    parser.add_argument(
        "-c",
        "--config",
        default="config.example.json",
        help="Path to JSON config file (default: config.example.json).",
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
        "--health",
        action="store_true",
        help="Check reachability and latency of all configured providers.",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    try:
        router = FallbackRouter.from_config(args.config)
    except FileNotFoundError:
        print(f"Error: Config file not found: {args.config}", file=sys.stderr)
        return 1

    if args.health:
        print("Checking provider health...\n")
        results = router.health_check()
        for name, status in results.items():
            if status.get("ok"):
                print(f"  [OK]   {name} ({status['latency_ms']} ms)")
            else:
                print(f"  [FAIL] {name} — {status.get('error', 'unreachable')}")
        return 0

    if not args.prompt:
        parser.print_help()
        return 1

    messages = [
        {"role": "system", "content": args.system},
        {"role": "user", "content": args.prompt},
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
            )
            print(result["content"])
            print(
                f"\n--- [{result['provider']} | {result['model']} | {result['latency_ms']} ms] ---",
                file=sys.stderr,
            )
        return 0
    except AllProvidersFailedError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
