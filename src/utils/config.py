"""
Configuration Management Module for AgentQuant
==============================================

Pydantic v2 Settings-based configuration with validation.
Loads from config.yaml and exposes a typed config object.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import yaml
from pydantic import BaseModel, Field, field_validator

from src.utils.paths import RUNS_DIR

logger = logging.getLogger(__name__)


class CacheConfig(BaseModel):
    ttl_hours: int = 24
    enabled: bool = True


class LLMConfig(BaseModel):
    provider: str = "gemini"
    model: str = "gemini-2.5-flash"
    temperature: float = 0.2
    max_retries: int = 2
    # Anthropic model ids were hard-coded in two modules. They are configurable
    # here, and can be overridden with AGENTQUANT_CLAUDE_MODEL (proposal planner)
    # and AGENTQUANT_TOOL_MODEL (tool-use loop).
    claude_model: str = "claude-sonnet-5-5"
    tool_model: str = "claude-opus-5-5"
    # OpenAI-compatible endpoint (vLLM, LiteLLM, Ollama, OpenRouter, OpenAI
    # itself, ...). Used by providers "openai" and "ollama"; provider "ollama"
    # falls back to http://localhost:11434/v1 when unset. Env override:
    # AGENTQUANT_LLM_BASE_URL (wins over this value).
    base_url: Optional[str] = None
    # Name of the env var holding the API key for that endpoint. It takes
    # priority over OPENAI_API_KEY; local servers may not need a key at all.
    api_key_env: str = "AGENTQUANT_LLM_API_KEY"

    @field_validator("provider")
    @classmethod
    def validate_provider(cls, v: str) -> str:
        allowed = {"gemini", "openai", "claude", "ollama"}
        if v not in allowed:
            raise ValueError(f"LLM provider must be one of {allowed}, got '{v}'")
        return v


class RiskConfig(BaseModel):
    max_drawdown: float = 0.20
    max_position_size: float = 0.50


class AgentConfig(BaseModel):
    max_iterations: int = 3
    min_acceptable_sharpe: float = 0.3
    run_interval: str = "daily"
    mode: str = "suggest_only"
    risk: RiskConfig = RiskConfig()
    # Fraction of trailing history reserved as a single held-out evaluation
    # window. The hypothesize/backtest/reflect retry loop only ever sees
    # data before this window, so repeated iterations cannot leak
    # information about the period the final accept/reject decision is
    # graded on. Set to 0 to disable (restores old in-sample-only behavior).
    holdout_fraction: float = 0.2
    # Tournament selection rule: "sharpe" (raw in-sample Sharpe, original)
    # or "dsr" (deflated Sharpe, penalizes winners of large trial families).
    selection: Literal["sharpe", "dsr"] = "sharpe"
    # Web-search backend for the agent's search tools: "linkup" (till-date,
    # sourced results; needs LINKUP_API_KEY, falls back to tavily without it)
    # or "tavily". Env override: AGENTQUANT_WEB_SEARCH_PROVIDER.
    web_search_provider: Literal["linkup", "tavily"] = "linkup"


class BacktestConfig(BaseModel):
    initial_cash: float = 100000
    slippage: float = 0.0005
    commission: float = 0.0001
    market_impact_bps: float = 5.0
    min_warmup_periods: int = 252
    peek_preflight: bool = True


class DreamConfig(BaseModel):
    """Offline consolidation ("dreaming") run by the memory sidecar."""
    interval_seconds: int = 900
    # Trials replayed on out-of-sample data per cycle.
    max_replays: int = 50
    # Length of the forward window used to replay an in-sample-only trial.
    oos_bars: int = 126
    # A replay window shorter than this is skipped until more data exists.
    min_oos_bars: int = 42
    # mem_reads audit rows older than this are pruned.
    read_log_retention_days: int = 30


class MemoryConfig(BaseModel):
    """Unified memory layer (src/memory). See agentquant-artifacts/docs/MEMORY_LAYER_DESIGN.md."""
    # off: no reads or writes. read: recall only. read_write: recall + record.
    mode: str = "read_write"
    k_beliefs: int = 6
    token_budget: int = 1200
    allow_seeds: bool = True
    max_seeds: int = 2
    # Legacy rows backfilled without market dates are invisible to dated
    # queries unless this is set; enabling it gives up the point-in-time
    # guarantee for those rows.
    include_undated: bool = False
    half_life_days: float = 730.0
    regime_tau: float = 1.5
    min_similarity: float = 0.05
    shrinkage_kappa: float = 1.0
    in_sample_penalty: float = 0.25
    dream: DreamConfig = DreamConfig()

    @field_validator("mode")
    @classmethod
    def validate_mode(cls, v: str) -> str:
        allowed = {"off", "read", "read_write"}
        if v not in allowed:
            raise ValueError(f"memory.mode must be one of {allowed}, got '{v}'")
        return v


class DataConfig(BaseModel):
    yfinance_period: str = "5y"
    fred_series: Dict[str, str] = Field(default_factory=dict)


class WhiteCircleRewardConfig(BaseModel):
    """White Circle (whitecircle.com) trajectory reward for the bounded
    self-improvement loop. Scores each candidate's agentic trajectory via
    the White Circle API (POST /api/events) against environment policies and
    vetoes promotion when the score falls below `min_score` -- the
    anti-reward-hacking guard: a candidate that games the validation metric
    but violates behavioural policies does not get promoted.

    Credentials come from env vars, never from this file:
      WHITECIRCLE_API_KEY   (required when enabled)
      WHITECIRCLE_BASE_URL  (optional; default https://us.whitecircle.com)
      WHITECIRCLE_ENVIRONMENT_ID (or set environment_id here)
    """
    enabled: bool = False
    environment_id: Optional[str] = None
    region: Literal["us", "eu"] = "us"
    # Policy ids to score against; empty = any flagged verdict scores 0.
    policies: List[str] = Field(default_factory=list)
    # Minimum trajectory score required for promotion (score is in [0, 1];
    # a flagged trajectory scores 0).
    min_score: float = 0.5


class RewardsConfig(BaseModel):
    whitecircle: WhiteCircleRewardConfig = WhiteCircleRewardConfig()


class StrategyGridEntry(BaseModel):
    """A single parameter set in a strategy's grid."""
    model_config = {"extra": "allow"}


class StrategyConfig(BaseModel):
    name: str
    default_params: Dict[str, Any] = Field(default_factory=dict)
    grid: List[Dict[str, Any]] = Field(default_factory=list)


class AppConfig(BaseModel):
    """Root configuration model for AgentQuant."""

    project_name: str = "AgentQuant"
    log_level: str = "INFO"
    data_path: str = "data_store"
    universe: List[str] = Field(default_factory=lambda: ["SPY", "QQQ", "IWM", "TLT", "GLD"])
    reference_asset: str = "SPY"
    vix_ticker: str = "^VIX"
    data: DataConfig = DataConfig()
    cache: CacheConfig = CacheConfig()
    llm: LLMConfig = LLMConfig()
    agent: AgentConfig = AgentConfig()
    backtest: BacktestConfig = BacktestConfig()
    strategies: List[StrategyConfig] = Field(default_factory=list)
    results_db_path: str = str(RUNS_DIR / "results.db")
    memory: MemoryConfig = MemoryConfig()
    rewards: RewardsConfig = RewardsConfig()

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = v.upper()
        if upper not in allowed:
            raise ValueError(f"log_level must be one of {allowed}, got '{v}'")
        return upper

    def get_strategy(self, name: str) -> Optional[StrategyConfig]:
        """Get a strategy config by name."""
        for s in self.strategies:
            if s.name == name:
                return s
        return None

    # Dict-like access for backward compatibility
    def __getitem__(self, key: str) -> Any:
        if hasattr(self, key):
            val = getattr(self, key)
            # Convert nested Pydantic models to dicts for backward compat
            if isinstance(val, BaseModel):
                return val.model_dump()
            return val
        raise KeyError(f"Config key '{key}' not found")

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default


def load_config(config_path: Optional[Path] = None) -> AppConfig:
    """Loads config.yaml and returns a validated AppConfig."""
    if config_path is None:
        config_path = Path(__file__).parent.parent.parent / "config.yaml"

    if not config_path.exists():
        logger.warning("config.yaml not found at %s, using defaults.", config_path)
        return AppConfig()

    with open(config_path, "r") as f:
        raw = yaml.safe_load(f) or {}

    return AppConfig(**raw)


# Load config once and make it available for import
config = load_config()
