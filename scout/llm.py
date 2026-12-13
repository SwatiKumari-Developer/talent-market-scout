"""LLM access: provider-agnostic, structured output with retry + fallback model.

Nodes call only the three functions at the bottom, which keeps the rest of the
graph testable (tests/demo patch these).
"""
import logging
import os
from functools import lru_cache

from langchain.chat_models import init_chat_model

log = logging.getLogger("scout.llm")


class LLMError(RuntimeError):
    pass


@lru_cache(maxsize=4)
def get_model(fallback: bool = False):
    name = os.getenv("FALLBACK_MODEL") if fallback else os.getenv(
        "LLM_MODEL", "gemini-2.5-flash"
    )

    if not name:
        return None

    provider = os.getenv("LLM_PROVIDER", "google_genai")

    return init_chat_model(name, model_provider=provider)


def structured(schema, messages, attempts: int = 2):
    """Return a validated `schema` instance. Retries, then tries the fallback model."""
    last = None
    for use_fallback in (False, True):
        model = get_model(use_fallback)
        if model is None:
            continue
        runnable = model.with_structured_output(schema)
        for i in range(attempts):
            try:
                out = runnable.invoke(messages)
                if isinstance(out, dict):
                    out = schema.model_validate(out)
                if out is None:
                    raise ValueError("model returned no structured output")
                return out
            except Exception as e:  # malformed output, rate limit, timeout...
                last = e
                log.warning("structured(%s) attempt %d failed (fallback=%s): %s",
                            schema.__name__, i + 1, use_fallback, e)
    raise LLMError(f"Structured output for {schema.__name__} failed: {last}")


def plan_tool_calls(messages, tools) -> list[dict]:
    """Ask the model which tool calls to make. Returns [{name, args}, ...]."""
    model = get_model(False).bind_tools(tools)
    try:
        resp = model.invoke(messages)
    except Exception as e:
        raise LLMError(f"Tool-calling failed: {e}")
    return [{"name": c["name"], "args": c["args"]} for c in (resp.tool_calls or [])]
