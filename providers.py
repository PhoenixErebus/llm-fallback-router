import json
import time
from typing import Any, Dict, Iterable, Iterator, List, Optional


PROVIDER_PRESETS: Dict[str, Dict[str, Any]] = {
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "api_key_env": "OPENAI_API_KEY",
        "api_format": "openai",
        "default_model": "gpt-4o-mini",
    },
    "anthropic": {
        "base_url": "https://api.anthropic.com/v1",
        "api_key_env": "ANTHROPIC_API_KEY",
        "api_format": "anthropic",
        "anthropic_version": "2023-06-01",
        "default_model": "claude-sonnet-4-20250514",
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "api_key_env": "GROQ_API_KEY",
        "api_format": "openai",
        "default_model": "openai/gpt-oss-20b",
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
        "api_format": "openai",
        "default_model": "openrouter/auto",
        "extra_headers": {"X-Title": "llm-fallback-router"},
    },
    "nvidia": {
        "base_url": "https://integrate.api.nvidia.com/v1",
        "api_key_env": "NVIDIA_API_KEY",
        "api_format": "openai",
        "default_model": "meta/llama-3.1-70b-instruct",
    },
    "cerebras": {
        "base_url": "https://api.cerebras.ai/v1",
        "api_key_env": "CEREBRAS_API_KEY",
        "api_format": "openai",
        "default_model": "llama-3.3-70b",
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "api_key_env": "GEMINI_API_KEY",
        "api_format": "openai",
        "default_model": "gemini-2.5-flash",
    },
    "deepseek": {
        "base_url": "https://api.deepseek.com/v1",
        "api_key_env": "DEEPSEEK_API_KEY",
        "api_format": "openai",
        "default_model": "deepseek-chat",
    },
    "mistral": {
        "base_url": "https://api.mistral.ai/v1",
        "api_key_env": "MISTRAL_API_KEY",
        "api_format": "openai",
        "default_model": "mistral-small-latest",
    },
    "together": {
        "base_url": "https://api.together.xyz/v1",
        "api_key_env": "TOGETHER_API_KEY",
        "api_format": "openai",
        "default_model": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
    },
    "fireworks": {
        "base_url": "https://api.fireworks.ai/inference/v1",
        "api_key_env": "FIREWORKS_API_KEY",
        "api_format": "openai",
        "default_model": "accounts/fireworks/models/llama-v3p3-70b-instruct",
    },
    "xai": {
        "base_url": "https://api.x.ai/v1",
        "api_key_env": "XAI_API_KEY",
        "api_format": "openai",
        "default_model": "grok-3-mini",
    },
    "ollama": {
        "base_url": "http://127.0.0.1:11434/v1",
        "api_format": "openai",
        "is_local": True,
        "default_model": "llama3.2",
    },
    "lmstudio": {
        "base_url": "http://127.0.0.1:1234/v1",
        "api_format": "openai",
        "is_local": True,
        "default_model": "local-model",
    },
    "vllm": {
        "base_url": "http://127.0.0.1:8000/v1",
        "api_format": "openai",
        "is_local": True,
        "default_model": "local-model",
    },
    "llamacpp": {
        "base_url": "http://127.0.0.1:8080/v1",
        "api_format": "openai",
        "is_local": True,
        "default_model": "local-model",
    },
}


def list_presets() -> List[Dict[str, Any]]:
    """Return sorted metadata for all built-in provider presets."""
    items: List[Dict[str, Any]] = []
    for key in sorted(PROVIDER_PRESETS):
        cfg = PROVIDER_PRESETS[key]
        items.append(
            {
                "preset": key,
                "base_url": cfg["base_url"],
                "api_format": cfg.get("api_format", "openai"),
                "api_key_env": cfg.get("api_key_env", ""),
                "default_model": cfg.get("default_model", ""),
                "is_local": bool(cfg.get("is_local", False)),
            }
        )
    return items


def normalize_provider(provider: Dict[str, Any]) -> Dict[str, Any]:
    """Expand an optional preset key and normalize provider defaults."""
    resolved = dict(provider)
    preset_raw = resolved.get("preset")
    if preset_raw:
        preset_key = str(preset_raw).strip().lower()
        if preset_key not in PROVIDER_PRESETS:
            raise ValueError(
                f"Unknown provider preset {preset_raw!r}. "
                f"Available: {', '.join(sorted(PROVIDER_PRESETS))}"
            )
        preset_cfg = PROVIDER_PRESETS[preset_key]
        resolved.setdefault("name", preset_key)
        resolved.setdefault("base_url", preset_cfg["base_url"])
        resolved.setdefault("api_format", preset_cfg.get("api_format", "openai"))
        if "api_key_env" in preset_cfg and "api_key_env" not in resolved and "api_key" not in resolved:
            resolved["api_key_env"] = preset_cfg["api_key_env"]
        if "is_local" in preset_cfg and "is_local" not in resolved:
            resolved["is_local"] = preset_cfg["is_local"]
        if "anthropic_version" in preset_cfg and "anthropic_version" not in resolved:
            resolved["anthropic_version"] = preset_cfg["anthropic_version"]
        if "default_model" in preset_cfg and not resolved.get("model"):
            resolved["model"] = preset_cfg["default_model"]
        preset_headers = dict(preset_cfg.get("extra_headers", {}))
        user_headers = dict(resolved.get("extra_headers", {}))
        if preset_headers or user_headers:
            preset_headers.update(user_headers)
            resolved["extra_headers"] = preset_headers

    resolved.setdefault("api_format", "openai")
    resolved.setdefault("name", resolved.get("model", "provider"))
    return resolved


def _extract_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return str(content)


def openai_to_anthropic_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Translate an OpenAI chat/completions payload to Anthropic /v1/messages format."""
    system_parts: List[str] = []
    anthropic_messages: List[Dict[str, Any]] = []

    for msg in payload.get("messages", []):
        role = msg.get("role", "user")
        content = msg.get("content")
        if role == "system":
            text = _extract_text(content)
            if text:
                system_parts.append(text)
            continue

        if role == "tool":
            tool_block = {
                "type": "tool_result",
                "tool_use_id": msg.get("tool_call_id", "tool_call"),
                "content": _extract_text(content),
            }
            if anthropic_messages and anthropic_messages[-1]["role"] == "user" and isinstance(
                anthropic_messages[-1]["content"], list
            ):
                anthropic_messages[-1]["content"].append(tool_block)
            else:
                anthropic_messages.append({"role": "user", "content": [tool_block]})
            continue

        if role == "assistant" and msg.get("tool_calls"):
            blocks: List[Dict[str, Any]] = []
            text = _extract_text(content)
            if text:
                blocks.append({"type": "text", "text": text})
            for tc in msg["tool_calls"]:
                fn = tc.get("function", {})
                raw_args = fn.get("arguments", "{}")
                if isinstance(raw_args, str):
                    try:
                        parsed_args = json.loads(raw_args) if raw_args else {}
                    except ValueError:
                        parsed_args = {"raw": raw_args}
                elif isinstance(raw_args, dict):
                    parsed_args = raw_args
                else:
                    parsed_args = {}
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": tc.get("id", "toolu_0"),
                        "name": fn.get("name", ""),
                        "input": parsed_args,
                    }
                )
            anthropic_messages.append({"role": "assistant", "content": blocks})
            continue

        anthropic_messages.append(
            {
                "role": "assistant" if role == "assistant" else "user",
                "content": _extract_text(content),
            }
        )

    max_tokens = payload.get("max_completion_tokens") or payload.get("max_tokens") or 1024
    out: Dict[str, Any] = {
        "model": payload["model"],
        "max_tokens": int(max_tokens),
        "messages": anthropic_messages,
    }
    if system_parts:
        out["system"] = "\n\n".join(system_parts)
    if payload.get("temperature") is not None:
        out["temperature"] = payload["temperature"]
    if payload.get("top_p") is not None:
        out["top_p"] = payload["top_p"]
    if payload.get("stream"):
        out["stream"] = True
    stop = payload.get("stop")
    if stop is not None:
        out["stop_sequences"] = [stop] if isinstance(stop, str) else list(stop)

    tools = payload.get("tools")
    if tools:
        ant_tools: List[Dict[str, Any]] = []
        for tool in tools:
            fn = tool.get("function", tool)
            ant_tools.append(
                {
                    "name": fn.get("name", ""),
                    "description": fn.get("description", ""),
                    "input_schema": fn.get("parameters", {"type": "object", "properties": {}}),
                }
            )
        out["tools"] = ant_tools

    tool_choice = payload.get("tool_choice")
    if tool_choice is not None:
        if tool_choice == "auto":
            out["tool_choice"] = {"type": "auto"}
        elif tool_choice == "required":
            out["tool_choice"] = {"type": "any"}
        elif isinstance(tool_choice, dict):
            fn_name = tool_choice.get("function", {}).get("name")
            if fn_name:
                out["tool_choice"] = {"type": "tool", "name": fn_name}

    return out


_ANTHROPIC_STOP_MAP = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "tool_use": "tool_calls",
}


def anthropic_to_openai_response(raw: Dict[str, Any], model: str) -> Dict[str, Any]:
    """Normalize an Anthropic /v1/messages response into OpenAI chat.completion format."""
    text_parts: List[str] = []
    tool_calls: List[Dict[str, Any]] = []

    for block in raw.get("content", []):
        btype = block.get("type")
        if btype == "text":
            text_parts.append(str(block.get("text", "")))
        elif btype == "tool_use":
            tool_calls.append(
                {
                    "id": block.get("id", "call_0"),
                    "type": "function",
                    "function": {
                        "name": block.get("name", ""),
                        "arguments": json.dumps(block.get("input", {})),
                    },
                }
            )

    content: Optional[str] = "".join(text_parts) if text_parts else (None if tool_calls else "")
    message: Dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls

    usage_in = raw.get("usage", {})
    prompt_tokens = int(usage_in.get("input_tokens", 0))
    completion_tokens = int(usage_in.get("output_tokens", 0))
    finish_reason = _ANTHROPIC_STOP_MAP.get(raw.get("stop_reason", "end_turn"), "stop")

    return {
        "id": raw.get("id", f"chatcmpl-{int(time.time())}"),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": raw.get("model", model),
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def anthropic_stream_to_openai_chunks(
    lines: Iterable[bytes],
    model: str,
) -> Iterator[str]:
    """Convert an Anthropic SSE byte stream into OpenAI SSE JSON chunk strings."""
    stream_id = f"chatcmpl-{int(time.time())}"
    created = int(time.time())
    tool_index = -1

    for raw_line in lines:
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line.startswith("data: "):
            continue
        data_str = line[6:]
        try:
            event = json.loads(data_str)
        except ValueError:
            continue

        etype = event.get("type")
        if etype == "message_start":
            msg = event.get("message", {})
            stream_id = msg.get("id", stream_id)
            model = msg.get("model", model)
            chunk = {
                "id": stream_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
            }
            yield json.dumps(chunk)
        elif etype == "content_block_start":
            block = event.get("content_block", {})
            if block.get("type") == "tool_use":
                tool_index += 1
                chunk = {
                    "id": stream_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": tool_index,
                                        "id": block.get("id", f"call_{tool_index}"),
                                        "type": "function",
                                        "function": {
                                            "name": block.get("name", ""),
                                            "arguments": "",
                                        },
                                    }
                                ]
                            },
                            "finish_reason": None,
                        }
                    ],
                }
                yield json.dumps(chunk)
        elif etype == "content_block_delta":
            delta = event.get("delta", {})
            dtype = delta.get("type")
            if dtype == "text_delta" and delta.get("text"):
                chunk = {
                    "id": stream_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": delta["text"]},
                            "finish_reason": None,
                        }
                    ],
                }
                yield json.dumps(chunk)
            elif dtype == "input_json_delta" and delta.get("partial_json"):
                chunk = {
                    "id": stream_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": max(0, tool_index),
                                        "function": {"arguments": delta["partial_json"]},
                                    }
                                ]
                            },
                            "finish_reason": None,
                        }
                    ],
                }
                yield json.dumps(chunk)
        elif etype == "message_delta":
            stop_reason = event.get("delta", {}).get("stop_reason")
            if stop_reason:
                chunk = {
                    "id": stream_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {},
                            "finish_reason": _ANTHROPIC_STOP_MAP.get(stop_reason, "stop"),
                        }
                    ],
                }
                yield json.dumps(chunk)