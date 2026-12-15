"""Settings read from the environment, so the same image runs with Ollama or the demo model."""

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Backend = Literal["ollama", "fake"]


class ConfigError(ValueError):
    """An environment variable has a value the app cannot use."""


@dataclass(frozen=True)
class Settings:
    #: ``ollama`` for the real model, ``fake`` for the rule-based demo model.
    llm: Backend = "ollama"
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:3b"
    ollama_timeout: float = 120.0
    data_dir: Path = Path("data/raw")
    max_steps: int = 6

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> "Settings":
        raw = env.get("LLM", cls.llm)
        if raw not in ("ollama", "fake"):
            raise ConfigError(f"LLM must be 'ollama' or 'fake', not {raw!r}")
        llm: Backend = "ollama" if raw == "ollama" else "fake"
        try:
            timeout = float(env.get("OLLAMA_TIMEOUT", cls.ollama_timeout))
            max_steps = int(env.get("MAX_STEPS", cls.max_steps))
        except ValueError as error:
            raise ConfigError(f"OLLAMA_TIMEOUT and MAX_STEPS must be numbers: {error}") from error
        if max_steps < 1:
            raise ConfigError("MAX_STEPS must be at least 1")
        return cls(
            llm=llm,
            ollama_url=env.get("OLLAMA_URL", cls.ollama_url),
            ollama_model=env.get("OLLAMA_MODEL", cls.ollama_model),
            ollama_timeout=timeout,
            data_dir=Path(env.get("DATA_DIR", str(cls.data_dir))),
            max_steps=max_steps,
        )
