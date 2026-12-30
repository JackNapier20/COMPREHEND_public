"""Small provider-response helpers shared across hierarchy pipelines."""

from __future__ import annotations

import os
import signal
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager

from openai import OpenAI, Timeout


API_TIMEOUT_SECONDS = float(os.environ.get("LLM_API_TIMEOUT_SECONDS", "120"))
GEMMA_REQUEST_VERSION = "greedy-user-turn-v1"


def gemma_request_policy() -> dict:
    mode = os.environ.get("GEMMA_CHAT_MODE", "legacy")
    policy = {"temperature": 0, "ignore_eos": False}
    if mode == "legacy":
        return {**policy, "request_version": GEMMA_REQUEST_VERSION,
                "stop": ["<end_of_turn>"]}
    if mode == "native":
        return {**policy, "request_version": "native-chat-v1",
                "chat_template_kwargs": {"enable_thinking": False}}
    raise ValueError("GEMMA_CHAT_MODE must be legacy or native")


class APICallTimeoutError(TimeoutError):
    """Raised when a synchronous provider call exceeds its hard deadline."""


@contextmanager
def _hard_deadline(seconds: float):
    """Interrupt blocking socket reads that SDK timeouts fail to stop."""
    if (
        seconds <= 0
        or not hasattr(signal, "SIGALRM")
        or threading.current_thread() is not threading.main_thread()
    ):
        yield
        return

    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.getitimer(signal.ITIMER_REAL)

    def handle_timeout(_signum, _frame):
        raise APICallTimeoutError(
            f"Provider call exceeded {seconds:g}-second hard deadline"
        )

    signal.signal(signal.SIGALRM, handle_timeout)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, *previous_timer)
        signal.signal(signal.SIGALRM, previous_handler)


def call_with_deadline(call, /, *args, timeout_seconds: float | None = None,
                       **kwargs):
    timeout = API_TIMEOUT_SECONDS if timeout_seconds is None else timeout_seconds
    with _hard_deadline(timeout):
        return call(*args, **kwargs)


def anthropic_text(client, *, attempts: int = 3, **request) -> str:
    """Return joined Anthropic text blocks, retrying empty/transient replies."""
    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            message = call_with_deadline(client.messages.create, **request)
            text = "\n".join(
                block.text.strip()
                for block in (message.content or [])
                if getattr(block, "text", "").strip()
            )
            if text:
                return text
            stop_reason = getattr(message, "stop_reason", None)
            last_error = RuntimeError(
                f"Anthropic returned no text blocks (stop_reason={stop_reason!r})"
            )
        except Exception as exc:
            last_error = exc
        if attempt < attempts:
            print(f"Anthropic call attempt {attempt} failed: {last_error}; retrying")
            time.sleep(2 ** (attempt - 1))
    raise RuntimeError(f"Anthropic call failed after {attempts} attempts") from last_error


def openai_chat_text(client, *, attempts: int = 3,
                     timeout_seconds: float | None = None,
                     reject_truncated: bool = False,
                     on_truncated: Callable[[str], str] | None = None,
                     **request) -> str:
    """Return OpenAI-compatible chat text with bounded empty/error retries."""
    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            response = call_with_deadline(
                client.chat.completions.create,
                timeout_seconds=timeout_seconds,
                **request,
            )
            choice = response.choices[0]
            text = (choice.message.content or "").strip()
            if text:
                if reject_truncated and getattr(choice, "finish_reason", None) == "length":
                    if on_truncated is not None:
                        return on_truncated(text)
                    raise RuntimeError(
                        "Local model reached the output-token limit without finishing; "
                        "inspect its response, EOS settings, and chat template. "
                        f"Response preview: {text[:240]!r}"
                    )
                return text
            reasoning = getattr(choice.message, "reasoning_content", "") or ""
            last_error = RuntimeError(
                "OpenAI-compatible API returned empty text "
                f"(finish_reason={getattr(choice, 'finish_reason', None)!r}, "
                f"reasoning_chars={len(reasoning)})"
            )
        except Exception as exc:
            last_error = exc
        if attempt < attempts:
            print(f"OpenAI call attempt {attempt} failed: {last_error}; retrying")
            time.sleep(2 ** (attempt - 1))
    raise RuntimeError(f"OpenAI call failed after {attempts} attempts") from last_error


def gemma_chat_text(config: dict, *, messages: list[dict],
                    max_tokens: int | None = None, attempts: int = 2,
                    on_truncated: Callable[[str], str] | None = None) -> str:
    """Bound local generation output and retry through the same served model."""
    model = config.get("model", "gemma-3-finetuned-merged-bf16")
    timeout = float(config.get("timeout_seconds", 600))
    token_limit = int(max_tokens if max_tokens is not None else config.get("max_tokens", 1024))
    if timeout <= 0 or token_limit <= 0:
        raise ValueError("Gemma timeout and output-token limit must be positive")
    policy = gemma_request_policy()
    messages = [dict(message) for message in messages]
    request = {"temperature": policy["temperature"],
               "extra_body": {"ignore_eos": policy["ignore_eos"]}}
    if "stop" in policy:
        # Older Gemma checkpoints were served without native system turns.
        instructions = []
        while messages and messages[0].get("role") == "system":
            instructions.append(messages.pop(0)["content"])
        if instructions:
            if not messages or messages[0].get("role") != "user":
                raise ValueError("Gemma system instructions must precede a user message")
            if not all(isinstance(text, str) for text in [*instructions, messages[0]["content"]]):
                raise ValueError("Gemma instruction folding requires text messages")
            messages[0]["content"] = "\n\n".join([*instructions, messages[0]["content"]])
        request["stop"] = policy["stop"]
    else:
        request["extra_body"]["chat_template_kwargs"] = policy["chat_template_kwargs"]
    client = OpenAI(
        api_key=config.get("api_key", "DUMMY"),
        base_url=config["base_url"],
        timeout=Timeout(timeout, connect=min(10.0, timeout)),
        max_retries=0,
    )
    try:
        return openai_chat_text(
            client, attempts=attempts, timeout_seconds=timeout, reject_truncated=True,
            on_truncated=on_truncated,
            model=model, messages=messages, max_tokens=token_limit,
            **request,
        )
    finally:
        client.close()


def together_chat_text(config: dict, *, messages: list[dict], attempts: int = 3,
                       max_tokens: int | None = None) -> str:
    """Call a Together-hosted model through its OpenAI-compatible endpoint."""
    api_key = (config or {}).get("api_key", "")
    model = (config or {}).get("model", "")
    if not api_key:
        raise ValueError("TOGETHER_API_KEY is not configured")
    if not model:
        raise ValueError("TOGETHER_MODEL is not configured")

    client = OpenAI(
        api_key=api_key,
        base_url=config.get("base_url", "https://api.together.xyz/v1"),
        timeout=API_TIMEOUT_SECONDS,
    )
    token_limit = max_tokens or int(config.get("max_tokens", 4096))
    retry_ceiling = max(
        token_limit,
        int(config.get("empty_retry_max_tokens", 16384)),
    )
    request = {
        "model": model,
        "messages": messages,
        "max_tokens": token_limit,
        "temperature": 0,
    }
    reasoning_effort = config.get("reasoning_effort")
    if reasoning_effort:
        request["extra_body"] = {"reasoning_effort": reasoning_effort}

    while True:
        try:
            return openai_chat_text(client, attempts=attempts, **request)
        except RuntimeError as exc:
            cause = exc
            empty_response = False
            while cause is not None:
                if "returned empty text" in str(cause):
                    empty_response = True
                    break
                cause = cause.__cause__
            current_limit = int(request["max_tokens"])
            if not empty_response or current_limit >= retry_ceiling:
                raise
            next_limit = min(current_limit * 2, retry_ceiling)
            print(
                "Together produced reasoning but no visible text; retrying "
                f"the same model with max_tokens={next_limit}"
            )
            request["max_tokens"] = next_limit
