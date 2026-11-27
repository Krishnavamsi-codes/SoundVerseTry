"""Free / local LLM providers behind the same tool-use interface as AnthropicProvider.

  GeminiProvider     - Google AI Studio key (free tier) via Gemini's OpenAI-compatible endpoint.
  OllamaProvider     - a local model through Ollama's native /api/chat (no key, no network beyond localhost).
  FallbackProvider   - tries providers in order (e.g. gemini -> ollama -> rules); every response records which
                       provider actually answered, and eval reports show it per turn.

The agent speaks Anthropic-style messages (tool_use / tool_result blocks); this module converts them to the
OpenAI chat format. Tool schemas are flattened ($ref inlined, oneOf -> anyOf, const -> enum) because Gemini's
schema subset rejects those keywords. The LLM still only returns tool calls; code validates and executes them.
"""
from __future__ import annotations

import copy
import json
import os
import time

import httpx

from beatagent.agent.llm import LLMResponse

_DROP = {"title", "discriminator", "examples", "$schema"}


def flatten_schema(schema: dict) -> dict:
    """Inline $defs/$ref and rewrite keywords outside the OpenAPI subset that Gemini accepts."""
    defs = schema.get("$defs", {}) or schema.get("definitions", {})

    def walk(node, depth=0):
        if depth > 30:
            return {}
        if isinstance(node, list):
            return [walk(n, depth + 1) for n in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            name = node["$ref"].split("/")[-1]
            merged = {**copy.deepcopy(defs.get(name, {})), **{k: v for k, v in node.items() if k != "$ref"}}
            return walk(merged, depth + 1)
        out = {}
        for k, v in node.items():
            if k in _DROP or k in ("$defs", "definitions"):
                continue
            if k == "oneOf":
                out["anyOf"] = walk(v, depth + 1)
            elif k == "const":
                out["enum"] = [v]
                if "type" not in node and isinstance(v, str):
                    out["type"] = "string"
            elif k == "default" and v is None:
                continue
            elif k in ("properties", "patternProperties"):
                out[k] = {pk: walk(pv, depth + 1) for pk, pv in v.items()}
            else:
                out[k] = walk(v, depth + 1)
        return out

    return walk(schema)


def to_oai_tools(tools: list[dict]) -> list[dict]:
    return [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                              "parameters": flatten_schema(t.get("input_schema", {"type": "object"}))}}
            for t in tools]


def to_oai_messages(system: str, messages: list[dict], native_ollama: bool = False) -> list[dict]:
    out = [{"role": "system", "content": system}]
    names = {}
    for m in messages:
        c = m["content"]
        if isinstance(c, str):
            out.append({"role": m["role"], "content": c})
            continue
        texts, calls, results = [], [], []
        for b in c:
            if b.get("type") == "text":
                texts.append(b["text"])
            elif b.get("type") == "tool_use":
                names[b["id"]] = b["name"]
                args = b.get("input", {})
                call = {"id": b["id"], "type": "function",
                        "function": {"name": b["name"],
                                     "arguments": args if native_ollama else json.dumps(args)}}
                if b.get("extra_content") and not native_ollama:  # Gemini: echo thought_signature back unchanged
                    call["extra_content"] = b["extra_content"]
                calls.append(call)
            elif b.get("type") == "tool_result":
                rc = b.get("content", "")
                rc = rc if isinstance(rc, str) else json.dumps(rc)
                r = {"role": "tool", "content": rc}
                if native_ollama:
                    r["tool_name"] = names.get(b["tool_use_id"], "")
                else:
                    r["tool_call_id"] = b["tool_use_id"]
                results.append(r)
        if calls:
            out.append({"role": "assistant", "content": "\n".join(texts), "tool_calls": calls})
        elif texts:
            out.append({"role": m["role"], "content": "\n".join(texts)})
        out.extend(results)
    return out


def _parse_args(a) -> dict:
    if isinstance(a, dict):
        return a
    try:
        return json.loads(a or "{}")
    except json.JSONDecodeError:
        return {"_unparseable": str(a)}


class GeminiProvider:
    """Google AI Studio (free tier) through the OpenAI-compatible endpoint."""
    name = "gemini"
    free = True
    BASE = "https://generativelanguage.googleapis.com/v1beta/openai"

    def __init__(self, model: str | None = None, api_key: str | None = None):
        self.model = model or os.environ.get("GEMINI_MODEL") or "gemini-flash-lite-latest"
        self.key = api_key or os.environ["GEMINI_API_KEY"]
        self.min_interval = float(os.environ.get("GEMINI_MIN_INTERVAL_S", "4"))  # free tier: ~15 req/min
        self._last = 0.0

    def call(self, system, messages, tools, tool_choice="any") -> LLMResponse:
        body = {"model": self.model, "messages": to_oai_messages(system, messages), "tools": to_oai_tools(tools),
                "tool_choice": "required" if tool_choice == "any" else "auto", "temperature": 0}
        for attempt in range(4):
            wait = self.min_interval - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            r = httpx.post(f"{self.BASE}/chat/completions", json=body, timeout=120,
                           headers={"Authorization": f"Bearer {self.key}"})
            if r.status_code in (429, 500, 503) and attempt < 3:
                time.sleep(10 * (attempt + 1))
                continue
            if r.status_code >= 400:
                raise RuntimeError(f"gemini HTTP {r.status_code}: {r.text[:300]}")
            break
        d = r.json()
        msg = d["choices"][0]["message"]
        u = d.get("usage", {}) or {}
        usage = {"input_tokens": u.get("prompt_tokens", 0), "output_tokens": u.get("completion_tokens", 0)}
        prov = f"gemini:{self.model}"
        for tc in msg.get("tool_calls") or []:
            f = tc["function"]
            extra = {"extra_content": tc["extra_content"]} if tc.get("extra_content") else {}
            return LLMResponse(f["name"], _parse_args(f.get("arguments")), tc.get("id") or "toolu_gemini", usage,
                               provider=prov, extra=extra)
        return LLMResponse("reply", {"text": msg.get("content") or ""}, usage=usage, provider=prov)


class OllamaProvider:
    """Local model via Ollama's native API (think=false, explicit context window so the tool list is not truncated)."""
    name = "ollama"
    free = True

    def __init__(self, model: str | None = None, base_url: str | None = None):
        self.model = model or os.environ.get("OLLAMA_MODEL") or "qwen3:8b"
        self.base = (base_url or os.environ.get("OLLAMA_BASE_URL") or "http://localhost:11434").rstrip("/")
        self.num_ctx = int(os.environ.get("OLLAMA_NUM_CTX", "8192"))

    def call(self, system, messages, tools, tool_choice="any") -> LLMResponse:
        sys = system + ("\nYou MUST answer by calling exactly one tool." if tool_choice == "any" else "")
        body = {"model": self.model, "messages": to_oai_messages(sys, messages, native_ollama=True),
                "tools": to_oai_tools(tools), "stream": False, "think": False,
                "options": {"temperature": 0, "num_ctx": self.num_ctx}}
        r = httpx.post(f"{self.base}/api/chat", json=body, timeout=600)
        if r.status_code >= 400:
            raise RuntimeError(f"ollama HTTP {r.status_code}: {r.text[:300]}")
        d = r.json()
        msg = d.get("message", {})
        usage = {"input_tokens": d.get("prompt_eval_count", 0), "output_tokens": d.get("eval_count", 0)}
        prov = f"ollama:{self.model}"
        for i, tc in enumerate(msg.get("tool_calls") or []):
            f = tc["function"]
            return LLMResponse(f["name"], _parse_args(f.get("arguments")), f"toolu_ollama_{int(time.time()*1000)}_{i}",
                               usage, provider=prov)
        if not (msg.get("content") or "").strip():
            raise RuntimeError("ollama returned neither a tool call nor text")
        return LLMResponse("reply", {"text": msg["content"]}, usage=usage, provider=prov)


class FallbackProvider:
    """Try providers in order. A provider that fails 4 times in a row is skipped for the rest of the session."""
    name = "fallback"

    def __init__(self, providers: list):
        self.providers = providers
        self.model = ">".join(f"{getattr(p, 'name', '?')}:{getattr(p, 'model', '')}" for p in providers)
        self.deterministic = False
        self.free = all(getattr(p, "free", False) or getattr(p, "deterministic", False) for p in providers)
        self.failures = {i: 0 for i in range(len(providers))}
        self.errors: list[str] = []

    def call(self, system, messages, tools, tool_choice="any") -> LLMResponse:
        last = None
        for i, p in enumerate(self.providers):
            if self.failures[i] >= 4:
                continue
            try:
                resp = p.call(system, messages, tools, tool_choice)
                self.failures[i] = 0
                if not resp.provider:
                    resp.provider = getattr(p, "name", "?")
                return resp
            except Exception as e:  # network down, quota, bad key -> next provider
                self.failures[i] += 1
                last = e
                self.errors.append(f"{getattr(p, 'name', '?')}: {e}"[:300])
                print(f"[llm] {getattr(p, 'name', '?')} failed ({str(e)[:160]}); trying next provider")
        raise RuntimeError(f"All LLM providers failed; last error: {last}")
