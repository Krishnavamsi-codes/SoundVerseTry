"""Environment-driven configuration (see .env.example)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Config:
    anthropic_api_key: str = ""
    llm_model: str = ""
    llm_replay: bool = True
    llm_max_usd: float = 5.0
    data_dir: Path = Path("data")
    splice_pre_roll_s: float = 0.007  # PLAN 6.4
    splice_crossfade_s: float = 0.010


def load_config() -> Config:
    return Config(
        anthropic_api_key=os.environ.get("ANTHROPIC_API_KEY", ""),
        llm_model=os.environ.get("LLM_MODEL", ""),
        llm_replay=os.environ.get("LLM_REPLAY", "1") == "1",
        llm_max_usd=float(os.environ.get("LLM_MAX_USD", "5")),
        data_dir=Path(os.environ.get("DATA_DIR", "data")),
    )
