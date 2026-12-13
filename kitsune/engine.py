"""Model client for any OpenAI-compatible server (PolyStrata, llama.cpp, vLLM, ...).

Integrates Rhodes.Core's StreamingThinkingFilter (<think> tag splitting) and
RepetitionDetector (halts runaway thinking loops) plus cached model resolution.
"""
from __future__ import annotations

import json
import time
from typing import AsyncIterator, Optional

import httpx

from .thinking import (
    EFFORT_MAP,
    RepetitionDetector,
    StreamingThinkingFilter,
    split_thinking,
)


class EngineError(RuntimeError):
    pass


class Engine:
    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        model: str = "",
        timeout: float = 900.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self._cached_default_model: str = ""
        self._cached_model_at: float = 0.0

    def reconfigure(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
    ) -> None:
        if base_url is not None and base_url.strip():
            self.base_url = base_url.strip().rstrip("/")
        if api_key is not None:
            self.api_key = api_key.strip()
        if model is not None:
            self.model = model.strip()
        self._cached_default_model = ""
        self._cached_model_at = 0.0

    # -- internals ---------------------------------------------------------
    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(self.timeout, connect=10.0),
            headers=self._headers(),
        )

    # -- public ------------------------------------------------------------
    async def list_models(self) -> list[str]:
        async with self._client() as client:
            r = await client.get("/models")
            r.raise_for_status()
            return [m["id"] for m in r.json().get("data", []) if m.get("id")]

    async def resolve_default_model(self) -> str:
        if self.model:
            return self.model
        now = time.time()
        if self._cached_default_model and (now - self._cached_model_at) < 30.0:
            return self._cached_default_model
        models = await self.list_models()
        if not models:
            raise EngineError("No models reported by the engine (/v1/models was empty)")
        self._cached_default_model = models[0]
        self._cached_model_at = now
        return models[0]

    async def health(self) -> dict:
        try:
            async with self._client() as client:
                r = await client.get("/models")
                r.raise_for_status()
                data = r.json().get("data", [])
                ids = [m.get("id") for m in data if m.get("id")]
                first = data[0] if data else {}
                ctx = first.get("context_length") or first.get("max_model_len") or first.get("max_context_length")
                if ids and not self.model:
                    self._cached_default_model = ids[0]
                    self._cached_model_at = time.time()
                return {
                    "reachable": True,
                    "base_url": self.base_url,
                    "models": ids,
                    "model": self.model or (ids[0] if ids else None),
                    "context_length": ctx,
                    "supported_efforts": first.get("supported_reasoning_efforts") or [],
                }
        except Exception as e:  # noqa: BLE001
            return {
                "reachable": False,
                "base_url": self.base_url,
                "error": str(e)[:200],
                "models": [],
                "model": None,
                "context_length": None,
                "supported_efforts": [],
            }

    async def stream_chat(
        self,
        messages: list[dict],
        tools: Optional[list[dict]] = None,
        thinking: str = "auto",
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> AsyncIterator[dict]:
        """Stream a chat completion with inline <think> filtering & loop protection."""
        try:
            resolved_model = model or await self.resolve_default_model()
        except Exception as e:  # noqa: BLE001
            yield {"type": "error", "text": f"Engine unreachable: {e}"}
            return

        body: dict = {
            "model": resolved_model,
            "messages": messages,
            "stream": True,
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        if max_tokens:
            body["max_tokens"] = max_tokens
        if temperature is not None:
            body["temperature"] = max(0.0, min(2.0, float(temperature)))
        effort = EFFORT_MAP.get(thinking)
        if effort:
            body["reasoning_effort"] = effort

        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls: dict[int, dict] = {}
        finish_reason: Optional[str] = None
        think_filter = StreamingThinkingFilter()
        rep_detector = RepetitionDetector()
        loop_stopped = False

        async with self._client() as client:
            try:
                async with client.stream("POST", "/chat/completions", json=body) as resp:
                    if resp.status_code != 200:
                        raw = (await resp.aread()).decode(errors="replace")
                        raise EngineError(f"HTTP {resp.status_code}: {raw[:400]}")
                    async for line in resp.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data)
                        except json.JSONDecodeError:
                            continue
                        if chunk.get("error"):
                            raise EngineError(str(chunk["error"])[:400])
                        for choice in chunk.get("choices", []):
                            delta = choice.get("delta") or {}
                            rc = delta.get("reasoning_content") or delta.get("reasoning")
                            if rc:
                                reasoning_parts.append(rc)
                                yield {"type": "thinking", "text": rc}
                                if rep_detector.feed(rc):
                                    loop_stopped = True
                                    finish_reason = "thinking_loop_stopped"
                                    break
                            c = delta.get("content")
                            if c:
                                for ev in think_filter.feed(c):
                                    if ev["type"] == "move_to_reasoning":
                                        # Reclassify buffered content emitted before </think>
                                        if content_parts:
                                            reasoning_parts.extend(content_parts)
                                            content_parts.clear()
                                        yield ev
                                    else:
                                        content_parts.append(ev["text"])
                                        yield ev
                                if think_filter.stop_requested:
                                    loop_stopped = True
                                    finish_reason = "thinking_loop_stopped"
                                    break
                            for tc in delta.get("tool_calls") or []:
                                idx = tc.get("index", 0)
                                slot = tool_calls.setdefault(
                                    idx,
                                    {
                                        "id": "",
                                        "type": "function",
                                        "function": {"name": "", "arguments": ""},
                                    },
                                )
                                if tc.get("id"):
                                    slot["id"] = tc["id"]
                                fn = tc.get("function") or {}
                                if fn.get("name"):
                                    slot["function"]["name"] += fn["name"]
                                if fn.get("arguments"):
                                    slot["function"]["arguments"] += fn["arguments"]
                            if choice.get("finish_reason"):
                                finish_reason = choice["finish_reason"]
                        if loop_stopped:
                            break
            except Exception as e:  # noqa: BLE001
                yield {"type": "error", "text": str(e)}
                return

        for ev in think_filter.flush():
            if ev["type"] == "delta":
                content_parts.append(ev["text"])
                yield ev

        final_calls = []
        for idx in sorted(tool_calls):
            call = tool_calls[idx]
            if not call["id"]:
                call["id"] = f"call_{idx}"
            final_calls.append(call)

        clean_reasoning, clean_content = split_thinking(
            "".join(content_parts), "".join(reasoning_parts)
        )
        yield {
            "type": "final",
            "content": clean_content,
            "reasoning": clean_reasoning,
            "tool_calls": final_calls,
            "finish_reason": finish_reason,
            "loop_stopped": loop_stopped,
        }

    async def complete(
        self,
        messages: list[dict],
        thinking: str = "off",
        max_tokens: Optional[int] = None,
        model: Optional[str] = None,
    ) -> str:
        """Non-streaming completion; returns cleaned assistant content."""
        resolved_model = model or await self.resolve_default_model()
        body: dict = {
            "model": resolved_model,
            "messages": messages,
            "stream": False,
        }
        if max_tokens:
            body["max_tokens"] = max_tokens
        effort = EFFORT_MAP.get(thinking)
        if effort:
            body["reasoning_effort"] = effort
        async with self._client() as client:
            r = await client.post("/chat/completions", json=body)
            if r.status_code != 200:
                raise EngineError(f"HTTP {r.status_code}: {r.text[:400]}")
            data = r.json()
        try:
            msg = data["choices"][0]["message"]
            _, answer = split_thinking(msg.get("content"), msg.get("reasoning_content"))
            return answer
        except (KeyError, IndexError):
            return ""
