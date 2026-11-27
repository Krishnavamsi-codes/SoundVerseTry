"""LLM access with disk cache, replay, cost ledger and budget guard (PLAN 6.6 steps 8-9).

Providers:
  AnthropicProvider  - the real thing (tool use, forced tool choice). Needs ANTHROPIC_API_KEY.
  RuleBasedProvider  - a deterministic offline STAND-IN that emulates the tool-call interface with regexes.
                       It is NOT an LLM. Everything downstream of the tool call (validation, resolve, engine,
                       echo) is identical. Eval reports always name the provider that produced the results.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "evals" / "llm_cache"


class BudgetExceeded(Exception):
    pass


@dataclass
class LLMResponse:
    tool: str
    args: dict
    tool_use_id: str = "toolu_local"
    usage: dict = field(default_factory=lambda: {"input_tokens": 0, "output_tokens": 0})
    cached: bool = False
    provider: str = ""
    text: str = ""
    extra: dict = field(default_factory=dict)  # provider data to echo back with the tool call (Gemini thought_signature)


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, model: str | None = None):
        import anthropic
        self.model = model or os.environ.get("LLM_MODEL") or "claude-sonnet-5-5"
        self.client = anthropic.Anthropic()

    def call(self, system, messages, tools, tool_choice="any") -> LLMResponse:
        r = self.client.messages.create(model=self.model, max_tokens=1500, system=system, messages=messages,
                                        tools=tools, tool_choice={"type": tool_choice})
        for blk in r.content:
            if blk.type == "tool_use":
                return LLMResponse(blk.name, dict(blk.input), blk.id,
                                   {"input_tokens": r.usage.input_tokens, "output_tokens": r.usage.output_tokens},
                                   provider=f"anthropic:{self.model}")
        txt = "".join(b.text for b in r.content if b.type == "text")
        return LLMResponse("reply", {"text": txt}, usage={"input_tokens": r.usage.input_tokens,
                                                          "output_tokens": r.usage.output_tokens},
                           provider=f"anthropic:{self.model}")


class LLM:
    def __init__(self, provider=None, replay: bool | None = None, ledger_path: Path | str | None = None,
                 max_usd: float | None = None, cache_dir: Path | None = None):
        self.provider = provider
        self.replay = (os.environ.get("LLM_REPLAY", "1") == "1") if replay is None else replay
        self.ledger_path = Path(ledger_path) if ledger_path else None
        self.max_usd = float(os.environ.get("LLM_MAX_USD", "5")) if max_usd is None else max_usd
        self.cache_dir = cache_dir or CACHE_DIR
        self.spent = 0.0
        self.price_in = float(os.environ.get("LLM_PRICE_IN_PER_MTOK", "3.0"))   # ASSUMPTION: verify current price
        self.price_out = float(os.environ.get("LLM_PRICE_OUT_PER_MTOK", "15.0"))
        self.calls = 0

    @property
    def provider_name(self) -> str:
        return getattr(self.provider, "name", "none")

    def _key(self, system, messages, tools) -> str:
        blob = json.dumps([self.provider_name, getattr(self.provider, "model", ""), system, messages, tools],
                          sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:32]

    def call(self, system, messages, tools, tool_choice="any") -> LLMResponse:
        self.calls += 1
        deterministic = getattr(self.provider, "deterministic", False)
        key = self._key(system, messages, tools)
        f = self.cache_dir / f"{key}.json"
        if not deterministic and f.exists():
            d = json.loads(f.read_text())
            return LLMResponse(d["tool"], d["args"], d.get("tool_use_id", "toolu_cached"), d.get("usage", {}),
                               cached=True, provider=d.get("provider", ""), extra=d.get("extra", {}))
        if not deterministic and self.replay:
            raise RuntimeError("LLM_REPLAY=1 and no cached response for this request. Set LLM_REPLAY=0 and "
                               "ANTHROPIC_API_KEY to make live calls.")
        if self.provider is None:
            raise RuntimeError("No LLM provider configured.")
        if self.spent >= self.max_usd:
            raise BudgetExceeded(f"LLM budget cap of ${self.max_usd:.2f} reached (spent ${self.spent:.2f}).")
        t0 = time.time()
        resp = self.provider.call(system, messages, tools, tool_choice)
        paid = (resp.provider or self.provider_name).startswith("anthropic")  # gemini free tier / ollama / rules cost $0
        cost = (resp.usage.get("input_tokens", 0) * self.price_in + resp.usage.get("output_tokens", 0) * self.price_out) / 1e6 if paid else 0.0
        self.spent += cost
        if self.ledger_path:
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            with self.ledger_path.open("a") as fh:
                fh.write(json.dumps({"t": time.time(), "provider": resp.provider or self.provider_name,
                                     "tool": resp.tool, "usage": resp.usage, "usd": round(cost, 6),
                                     "latency_s": round(time.time() - t0, 3)}) + "\n")
        if not deterministic:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps({"tool": resp.tool, "args": resp.args, "tool_use_id": resp.tool_use_id,
                                     "usage": resp.usage, "provider": resp.provider, "extra": resp.extra}))
        return resp


def build_provider_chain(spec: str | None = None):
    """LLM_PROVIDERS (comma list, in priority order) -> one provider. Entries without a key are skipped.
    Known: anthropic, gemini, ollama, rules. Default: anthropic,gemini,ollama,rules."""
    from beatagent.agent.openai_compat import FallbackProvider, GeminiProvider, OllamaProvider
    from beatagent.agent.rulebased import RuleBasedProvider
    spec = spec or os.environ.get("LLM_PROVIDERS") or "anthropic,gemini,ollama,rules"
    chain = []
    for name in [s.strip().lower() for s in spec.split(",") if s.strip()]:
        if name == "anthropic" and os.environ.get("ANTHROPIC_API_KEY"):
            chain.append(AnthropicProvider())
        elif name == "gemini" and os.environ.get("GEMINI_API_KEY"):
            chain.append(GeminiProvider())
        elif name == "ollama":
            chain.append(OllamaProvider())
        elif name == "rules":
            chain.append(RuleBasedProvider())
    if not chain:
        return RuleBasedProvider()
    return chain[0] if len(chain) == 1 else FallbackProvider(chain)


def default_llm(ledger_path=None) -> LLM:
    """LLM_REPLAY=0 -> live provider chain from LLM_PROVIDERS (see build_provider_chain); else the offline stand-in."""
    import beatagent.config  # noqa: F401  (loads .env so evals and the server see the same settings)
    from beatagent.agent.rulebased import RuleBasedProvider
    if os.environ.get("LLM_REPLAY", "1") == "0":
        return LLM(build_provider_chain(), replay=False, ledger_path=ledger_path)
    return LLM(RuleBasedProvider(), replay=False, ledger_path=ledger_path)
