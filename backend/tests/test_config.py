from pathlib import Path

import pytest

from prf_agent.config import ConfigError, Settings


def test_defaults_point_at_a_local_ollama() -> None:
    settings = Settings.from_env({})

    assert settings == Settings(
        llm="ollama",
        ollama_url="http://localhost:11434",
        ollama_model="qwen2.5:3b",
        ollama_timeout=120.0,
        data_dir=Path("data/raw"),
        max_steps=6,
    )


def test_every_setting_comes_from_the_environment() -> None:
    env = {
        "LLM": "fake",
        "OLLAMA_URL": "http://ollama:11434",
        "OLLAMA_MODEL": "qwen2.5:7b",
        "OLLAMA_TIMEOUT": "300",
        "DATA_DIR": "/data",
        "MAX_STEPS": "4",
    }

    assert Settings.from_env(env) == Settings(
        llm="fake",
        ollama_url="http://ollama:11434",
        ollama_model="qwen2.5:7b",
        ollama_timeout=300.0,
        data_dir=Path("/data"),
        max_steps=4,
    )


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"LLM": "openai"}, "LLM must be 'ollama' or 'fake', not 'openai'"),
        ({"MAX_STEPS": "six"}, "must be numbers"),
        ({"OLLAMA_TIMEOUT": "soon"}, "must be numbers"),
        ({"MAX_STEPS": "0"}, "MAX_STEPS must be at least 1"),
    ],
)
def test_bad_values_are_refused(env: dict[str, str], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        Settings.from_env(env)
