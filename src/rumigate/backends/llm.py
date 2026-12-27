"""Zero-dependency multi-provider LLM backend (OpenAI, Anthropic, Gemini, Ollama/OpenAI-compatible)."""

from __future__ import annotations

import json
import math
import os
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol

MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-5.1": (2.50, 10.00),
    "gpt-5-mini": (0.25, 2.00),
    "gpt-4o-mini": (0.15, 0.60),
    "claude-opus-4-6": (15.00, 75.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-haiku-4-5": (0.80, 4.00),
    "gemini-3.8-flash": (0.15, 0.60),
    "gemini-3.6-flash": (0.10, 0.40),
    "ollama": (0.0, 0.0),
    "default": (0.25, 2.00),
}


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, int(math.ceil(len(text) / 3.8)))


def estimate_cost_usd(in_tokens: int, out_tokens: int, model: str) -> float:
    low = (model or "").lower()
    in_p, out_p = MODEL_PRICING_PER_1M["default"]
    for prefix, prices in MODEL_PRICING_PER_1M.items():
        if prefix != "default" and low.startswith(prefix):
            in_p, out_p = prices
            break
    if any(tok in low for tok in ("llama", "qwen", "mistral", "phi", "gemma", "deepseek")):
        in_p, out_p = (0.0, 0.0)
    return (max(0, in_tokens) * in_p + max(0, out_tokens) * out_p) / 1_000_000.0


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    model: str
    cost_usd: float


class LLMBackend(Protocol):
    model: str

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> LLMResponse:
        ...


class HTTPBackend:
    """Zero-dependency HTTP LLM client supporting OpenAI, Anthropic, Gemini, and local Ollama."""

    def __init__(
        self,
        provider: str = "openai",
        model: str = "gpt-5-mini",
        api_key: str = "",
        base_url: str = "",
        timeout_seconds: int = 45,
    ) -> None:
        self.provider = provider.lower().strip()
        self.model = model
        self.api_key = api_key or self._default_env_key(self.provider)
        self.base_url = base_url
        self.timeout_seconds = timeout_seconds

    @staticmethod
    def _default_env_key(provider: str) -> str:
        if provider == "openai":
            return os.environ.get("OPENAI_API_KEY", "")
        if provider == "anthropic":
            return os.environ.get("ANTHROPIC_API_KEY", "")
        if provider == "gemini":
            return os.environ.get("GEMINI_API_KEY", "")
        return os.environ.get("OPENAI_API_KEY", "")

    def _post(self, url: str, payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
        req_headers = {"Content-Type": "application/json", "Accept": "application/json", **headers}
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=req_headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> LLMResponse:
        est_in = estimate_tokens(system_prompt) + estimate_tokens(user_prompt)

        if self.provider in ("openai", "openai-compatible", "ollama"):
            default_base = "http://127.0.0.1:11434/v1" if self.provider == "ollama" else "https://api.openai.com/v1"
            base = (self.base_url or default_base).rstrip("/")
            headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
            data = self._post(
                f"{base}/chat/completions",
                {
                    "model": self.model,
                    "temperature": temperature,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                },
                headers,
            )
            text = str(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
            usage = data.get("usage") or {}
            in_tok = int(usage.get("prompt_tokens") or est_in)
            out_tok = int(usage.get("completion_tokens") or estimate_tokens(text))
            return LLMResponse(text, in_tok, out_tok, self.model, estimate_cost_usd(in_tok, out_tok, self.model))

        if self.provider == "anthropic":
            base = (self.base_url or "https://api.anthropic.com").rstrip("/")
            headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"}
            sys_payload: Any = (
                [{"type": "text", "text": system_prompt, "cache_control": {"type": "ephemeral"}}]
                if estimate_tokens(system_prompt) >= 120
                else system_prompt
            )
            data = self._post(
                f"{base}/v1/messages",
                {
                    "model": self.model,
                    "max_tokens": 2048,
                    "temperature": temperature,
                    "system": sys_payload,
                    "messages": [{"role": "user", "content": user_prompt}],
                },
                headers,
            )
            blocks = data.get("content") or []
            text = "".join(str(b.get("text") or "") for b in blocks if isinstance(b, dict)).strip()
            usage = data.get("usage") or {}
            in_tok = int(usage.get("input_tokens") or est_in)
            out_tok = int(usage.get("output_tokens") or estimate_tokens(text))
            return LLMResponse(text, in_tok, out_tok, self.model, estimate_cost_usd(in_tok, out_tok, self.model))

        if self.provider == "gemini":
            base = (self.base_url or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
            model_q = urllib.parse.quote(self.model, safe="")
            data = self._post(
                f"{base}/models/{model_q}:generateContent",
                {
                    "systemInstruction": {"parts": [{"text": system_prompt}]},
                    "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                    "generationConfig": {"temperature": temperature},
                },
                {"x-goog-api-key": self.api_key},
            )
            cands = data.get("candidates") or []
            parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
            text = "".join(str(p.get("text") or "") for p in parts if isinstance(p, dict)).strip()
            meta = data.get("usageMetadata") or {}
            in_tok = int(meta.get("promptTokenCount") or est_in)
            out_tok = int(meta.get("candidatesTokenCount") or estimate_tokens(text))
            return LLMResponse(text, in_tok, out_tok, self.model, estimate_cost_usd(in_tok, out_tok, self.model))

        raise ValueError(f"Unsupported provider: {self.provider}")
