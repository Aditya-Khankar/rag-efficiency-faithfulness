from __future__ import annotations

import asyncio
import os
import re
import sqlite3
import time
from contextlib import closing
from datetime import date
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from .generation import SYSTEM_INSTRUCTION, _cache_path, _cached, _open_cache


def run_gemini_prompt_map(
    config: dict[str, Any], root: Path, prompt_by_hash: dict[str, str],
    max_api_calls: int, stage_label: str,
) -> dict[str, Any]:
    if max_api_calls < 0:
        raise ValueError("max_api_calls cannot be negative")
    generation = config["generation"]
    if max_api_calls > int(generation["active_rate_limits"]["rpd"]):
        raise ValueError("max_api_calls exceeds configured daily request limit")
    cache_path = _cache_path(config, root)
    uncached: list[tuple[str, str]] = []
    with closing(_open_cache(cache_path)) as connection:
        for digest, prompt in prompt_by_hash.items():
            if _cached(connection, digest) is None:
                uncached.append((digest, prompt))
    planned = uncached[:max_api_calls]
    if not planned:
        return {"api_calls_made": 0, "successful_responses": 0,
                "remaining_prompts": len(uncached), "error_types": []}

    load_dotenv(root / ".env", override=False)
    key_name = str(generation["api_key_env"])
    api_key = os.environ.get(key_name)
    if not api_key:
        raise RuntimeError(f"Set {key_name} in the local .env file before generation")
    from google import genai
    from google.genai import types

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            api_version=str(generation.get("api_version", "v1beta")),
            timeout=120_000,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )
    model_id = str(generation["model_id"])
    rpm = min(int(generation["active_rate_limits"]["rpm"]), int(generation["target_rpm"]))
    tpm = int(generation["active_rate_limits"]["tpm"])
    max_tokens = int(generation["max_output_tokens"])
    interval = 60.0 / rpm
    estimates = [(len(SYSTEM_INSTRUCTION) + len(prompt) + 3) // 4 + max_tokens
                 for _, prompt in planned]
    for start in range(0, len(estimates), rpm):
        if sum(estimates[start:start + rpm]) > tpm:
            raise ValueError("Planned Step 6 requests exceed the configured TPM budget for one minute")

    def retry_delay(exc: Exception, attempt: int) -> float:
        response = getattr(exc, "response", None)
        headers = getattr(response, "headers", {}) or {}
        raw = headers.get("Retry-After") or headers.get("retry-after")
        if raw:
            try:
                return max(1.0, float(raw))
            except (TypeError, ValueError):
                pass
        for attr in ("retry_delay", "retry_after"):
            value = getattr(exc, attr, None)
            if value is not None:
                seconds = getattr(value, "total_seconds", None)
                if callable(seconds):
                    return max(1.0, float(seconds()))
                try:
                    return max(1.0, float(value))
                except (TypeError, ValueError):
                    pass
        message = str(getattr(exc, "message", "") or exc)
        match = re.search(r"(?:retryDelay|retry delay)[\"'=: ]+([0-9]+(?:\.[0-9]+)?)s", message, re.I)
        if match:
            return max(1.0, float(match.group(1)))
        return min(300.0, 30.0 * (2 ** (attempt - 1)))

    async def call_one(digest: str, prompt: str, connection: sqlite3.Connection) -> str | None:
        for attempt in range(1, 6):
            try:
                response = await client.aio.interactions.create(
                    model=model_id,
                    system_instruction=SYSTEM_INSTRUCTION,
                    input=prompt,
                    generation_config={"temperature": float(generation["temperature"]),
                                       "max_output_tokens": max_tokens},
                )
            except Exception as exc:
                status = getattr(exc, "status_code", None)
                if status is None:
                    status = getattr(getattr(exc, "response", None), "status_code", None)
                details = str(getattr(exc, "message", "") or exc).casefold()
                exhausted = status == 429 and any(term in details for term in
                    ("per day", "per_day", "daily quota", "requests_per_day", "quota exceeded"))
                if status == 429 and not exhausted and attempt < 5:
                    delay = retry_delay(exc, attempt)
                    print(f"{stage_label} received 429; waiting {delay:g}s before retry {attempt + 1}/5.", flush=True)
                    await asyncio.sleep(delay)
                    continue
                suffix = f":{status}" if status is not None else ""
                return f"{type(exc).__name__}{suffix}"
            answer = str(response.output_text or "").strip()
            if not answer:
                return "EmptyModelOutput"
            connection.execute(
                "INSERT OR REPLACE INTO responses "
                "(prompt_hash, model_id, answer, interaction_id, created_at) VALUES (?, ?, ?, ?, ?)",
                (digest, model_id, answer, getattr(response, "id", None), date.today().isoformat()),
            )
            connection.commit()
            return None

    async def run() -> tuple[int, int, list[str]]:
        attempted = succeeded = 0
        errors: list[str] = []
        try:
            cooldown = float(generation["initial_rpm_cooldown_seconds"])
            if cooldown > 0:
                print(f"Waiting {cooldown:g}s before {stage_label} generation.", flush=True)
                await asyncio.sleep(cooldown)
            with closing(_open_cache(cache_path)) as connection:
                for index, (digest, prompt) in enumerate(planned):
                    started = time.monotonic()
                    attempted += 1
                    print(f"{stage_label} requests attempted: {attempted}/{max_api_calls}", flush=True)
                    error = await call_one(digest, prompt, connection)
                    if error:
                        errors.append(error)
                        if error.endswith(":429") or any(
                                f":{code}" in error for code in (500, 502, 503, 504, 529)):
                            print(f"Stopping {stage_label} because the provider quota or service is unavailable after retries.",
                                  flush=True)
                            break
                    else:
                        succeeded += 1
                    if index + 1 < len(planned):
                        pause = interval - (time.monotonic() - started)
                        if pause > 0:
                            await asyncio.sleep(pause)
        finally:
            await client.aio.aclose()
        return attempted, succeeded, errors

    attempted, succeeded, errors = asyncio.run(run())
    with closing(_open_cache(cache_path)) as connection:
        remaining = sum(_cached(connection, digest) is None for digest in prompt_by_hash)
    return {"api_calls_made": attempted, "successful_responses": succeeded,
            "remaining_prompts": remaining, "error_types": errors}
