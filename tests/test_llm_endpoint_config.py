"""Tests: OpenAI-compatible endpoint configuration and the config CLI."""
import sys
import types
from pathlib import Path

import yaml

from src.agent.base_planner import OpenAIPlanner, create_planner
from src.cli import _config_set_value, build_parser
from src.utils.config import LLMConfig, config


def _fake_openai_module(monkeypatch) -> types.ModuleType:
    """Register a minimal fake `openai` package so availability checks pass offline."""
    fake = types.ModuleType("openai")

    class _FakeClient:
        def __init__(self, api_key=None, base_url=None):
            self.api_key = api_key
            self.base_url = base_url

    fake.OpenAI = _FakeClient
    monkeypatch.setitem(sys.modules, "openai", fake)
    return fake


def test_llm_config_accepts_endpoint_fields():
    cfg = LLMConfig(
        provider="openai",
        model="qwen2.5:7b",
        base_url="http://localhost:8000/v1",
        api_key_env="MY_ENDPOINT_KEY",
    )
    assert cfg.base_url == "http://localhost:8000/v1"
    assert cfg.api_key_env == "MY_ENDPOINT_KEY"
    assert cfg.provider == "openai"


def test_planner_uses_configured_endpoint(monkeypatch):
    _fake_openai_module(monkeypatch)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("AGENTQUANT_LLM_BASE_URL", raising=False)
    monkeypatch.delenv(config.llm.api_key_env, raising=False)
    monkeypatch.setattr(config.llm, "provider", "openai")
    monkeypatch.setattr(config.llm, "base_url", "http://localhost:8000/v1")
    monkeypatch.setattr(config.llm, "model", "qwen2.5:7b")

    planner = OpenAIPlanner()
    # A configured base_url is enough: local servers may not need a key.
    assert planner.is_available() is True
    assert planner._base_url == "http://localhost:8000/v1"
    assert planner._model_name == "qwen2.5:7b"
    assert planner._api_key == ""


def test_base_url_env_override_wins(monkeypatch):
    _fake_openai_module(monkeypatch)
    monkeypatch.delenv("AGENTQUANT_LLM_BASE_URL", raising=False)
    monkeypatch.setattr(config.llm, "provider", "openai")
    monkeypatch.setattr(config.llm, "base_url", "http://from-config/v1")
    monkeypatch.setenv("AGENTQUANT_LLM_BASE_URL", "http://from-env/v1")

    assert OpenAIPlanner()._base_url == "http://from-env/v1"


def test_api_key_env_takes_priority(monkeypatch):
    _fake_openai_module(monkeypatch)
    monkeypatch.setattr(config.llm, "provider", "openai")
    monkeypatch.setattr(config.llm, "api_key_env", "AGENTQUANT_LLM_API_KEY")
    monkeypatch.setenv("AGENTQUANT_LLM_API_KEY", "key-from-custom-env")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-key-from-openai-env")

    assert OpenAIPlanner()._api_key == "key-from-custom-env"


def test_ollama_routes_to_openai_compatible_planner(monkeypatch):
    _fake_openai_module(monkeypatch)
    monkeypatch.delenv("AGENTQUANT_LLM_BASE_URL", raising=False)
    monkeypatch.delenv(config.llm.api_key_env, raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(config.llm, "provider", "ollama")
    monkeypatch.setattr(config.llm, "model", "llama3.2")

    planner = create_planner()
    assert isinstance(planner, OpenAIPlanner)
    assert planner._base_url == "http://localhost:11434/v1"
    assert planner._model_name == "llama3.2"


def test_gemini_default_model_gets_provider_default(monkeypatch):
    _fake_openai_module(monkeypatch)
    monkeypatch.delenv("AGENTQUANT_LLM_BASE_URL", raising=False)
    monkeypatch.setattr(config.llm, "provider", "openai")
    monkeypatch.setattr(config.llm, "model", "gemini-2.5-flash")

    # Keep the legacy gpt-4o-mini default when the model was not configured.
    assert OpenAIPlanner()._model_name == "gpt-4o-mini"


def test_cli_config_subcommand_parses():
    parser = build_parser()
    args = parser.parse_args(["config", "set", "llm.provider", "openai"])
    assert args.action == "set"
    assert args.key == "llm.provider"
    assert args.value == "openai"

    args = parser.parse_args(["config", "get", "llm.base_url"])
    assert args.action == "get"

    args = parser.parse_args(["config", "show"])
    assert args.action == "show"


def _sample_config(tmp_path: Path) -> Path:
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        'log_level: "INFO"\n'
        "\n"
        "llm:\n"
        '  provider: "gemini"  # provider comment survives\n'
        '  model: "gemini-2.5-flash"\n'
        "  temperature: 0.2\n"
        "\n"
        "# LLM configuration comment\n"
        "agent:\n"
        "  max_iterations: 3\n"
    )
    return cfg


def test_config_set_inserts_new_key_and_keeps_comments(tmp_path):
    cfg = _sample_config(tmp_path)

    _config_set_value("llm.base_url", "http://localhost:11434/v1", str(cfg))

    data = yaml.safe_load(cfg.read_text())
    assert data["llm"]["base_url"] == "http://localhost:11434/v1"
    # Existing lines and comments are untouched.
    text = cfg.read_text()
    assert "provider comment survives" in text
    assert "# LLM configuration comment" in text
    assert 'provider: "gemini"' in text


def test_config_set_replaces_existing_key(tmp_path):
    cfg = _sample_config(tmp_path)

    _config_set_value("llm.provider", "openai", str(cfg))
    _config_set_value("agent.max_iterations", "5", str(cfg))
    _config_set_value("log_level", "DEBUG", str(cfg))

    data = yaml.safe_load(cfg.read_text())
    assert data["llm"]["provider"] == "openai"
    assert data["agent"]["max_iterations"] == 5
    assert data["log_level"] == "DEBUG"
    assert "provider comment survives" in cfg.read_text()


def test_config_set_appends_missing_section(tmp_path):
    cfg = tmp_path / "config.yaml"
    cfg.write_text('log_level: "INFO"\n')

    _config_set_value("llm.base_url", "http://x/v1", str(cfg))

    data = yaml.safe_load(cfg.read_text())
    assert data["llm"]["base_url"] == "http://x/v1"
    assert data["log_level"] == "INFO"


def test_config_set_coerces_scalars(tmp_path):
    cfg = _sample_config(tmp_path)

    _config_set_value("agent.holdout_fraction", "0.25", str(cfg))
    _config_set_value("cache.enabled", "false", str(cfg))

    data = yaml.safe_load(cfg.read_text())
    assert data["agent"]["holdout_fraction"] == 0.25
    assert data["cache"]["enabled"] is False
