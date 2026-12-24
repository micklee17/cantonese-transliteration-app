#!/usr/bin/env python3
"""Shared async DashScope OpenAI-compatible client with 403 quota failover."""

from __future__ import annotations

import asyncio
import json
import os
import re
from typing import Any

from openai import AsyncOpenAI

DASHSCOPE_BASE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
SYNTH_MODELS = [
    "qwen3.7-plus",
    "qwen3.5-plus",
    "deepseek-v4-pro",
    "qwen3.8-flash",
    "deepseek-v4.1-flash",
]
JUDGE_MODELS = ["qwen3.8-max", "deepseek-v4-pro"]


def make_client() -> AsyncOpenAI:
    api_key = os.environ.get("ALICLOUD_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("ALICLOUD_API_KEY is missing from environment!")
    return AsyncOpenAI(base_url=DASHSCOPE_BASE_URL, api_key=api_key, timeout=120.0)


def extract_json_array(text: str) -> list[dict[str, Any]]:
    cleaned = text.strip()
    a, b = cleaned.find("["), cleaned.rfind("]")
    if a == -1 or b <= a:
        raise ValueError(f"Missing JSON array in response: {cleaned[:160]}")
    snippet = cleaned[a : b + 1]
    # Remove accidental trailing commas before ] or }
    snippet = re.sub(r",\s*([\]}])", r"\1", snippet)
    arr = json.loads(snippet)
    if not isinstance(arr, list):
        raise ValueError("Parsed JSON root is not a list")
    return [x for x in arr if isinstance(x, dict)]


class FailoverCaller:
    """Thread/async-safe DashScope caller that remembers 403-exhausted models."""

    def __init__(self, models: list[str], max_concurrency: int = 10) -> None:
        self.client = make_client()
        self.models = list(models)
        self.exhausted: set[str] = set()
        self.sem = asyncio.Semaphore(max_concurrency)

    def _next_model(self, offset: int = 0) -> str:
        avail = [m for m in self.models if m not in self.exhausted]
        if not avail:
            raise RuntimeError(f"All DashScope models exhausted or unavailable: {self.models}")
        return avail[offset % len(avail)]

    async def chat_json_array(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.2,
        max_tokens: int = 3500,
        retries: int = 6,
    ) -> list[dict[str, Any]]:
        offset = 0
        last_err: Exception | None = None
        for attempt in range(retries):
            model = self._next_model(offset)
            async with self.sem:
                try:
                    resp = await self.client.chat.completions.create(
                        model=model,
                        messages=[
                            {"role": "system", "content": system},
                            {"role": "user", "content": user},
                        ],
                        temperature=temperature,
                        max_tokens=max_tokens,
                        extra_body={"enable_thinking": False},
                    )
                    content = resp.choices[0].message.content or ""
                    return extract_json_array(content)
                except Exception as exc:
                    last_err = exc
                    msg = str(exc).lower()
                    code = getattr(exc, "status_code", None)
                    if code == 403 or "free quota" in msg or "arrearage" in msg or "allocatequota" in msg:
                        if model not in self.exhausted:
                            print(f"[failover] Model {model} quota exhausted (403); switching to next available.", flush=True)
                        self.exhausted.add(model)
                        continue
                    offset += 1
                    await asyncio.sleep(min(8.0, 1.2 * (attempt + 1)))
        raise RuntimeError(f"DashScope call failed after {retries} attempts: {last_err}")
