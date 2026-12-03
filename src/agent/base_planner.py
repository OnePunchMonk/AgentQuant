"""
Base Planner — LLM Abstraction Layer
=====================================

Provides BasePlanner ABC with concrete implementations for Gemini, OpenAI
(and any OpenAI-compatible endpoint), Claude, and fallback (no-LLM) planners.
Factory function reads provider from config.
"""

import json
import logging
import os
import time
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, TypeVar

from dotenv import load_dotenv

from src.utils.config import config

logger = logging.getLogger(__name__)

load_dotenv()

T = TypeVar("T")

_PLACEHOLDER_KEYS = {"your_gemini_api_key_here", "you api key"}

# Default base URLs when the provider is an OpenAI-compatible local server.
_OLLAMA_BASE_URL = "http://localhost:11434/v1"
_OLLAMA_DEFAULT_MODEL = "llama3.2"
_OPENAI_DEFAULT_MODEL = "gpt-4o-mini"


def _looks_like_valid_key(key: str) -> bool:
    """Basic sanity check to reject empty/placeholder/malformed API keys early."""
    key = key.strip()
    if not key or key.lower() in _PLACEHOLDER_KEYS:
        return False
    return len(key) >= 16 and " " not in key


def _call_with_retry(fn: Callable[[], T], max_retries: int, backoff_seconds: float = 1.0) -> T:
    """Call `fn`, retrying on exception up to `max_retries` times with linear backoff."""
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as e:
            last_exc = e
            if attempt < max_retries:
                logger.warning(
                    "LLM call failed (attempt %d/%d; %s). Retrying...",
                    attempt + 1, max_retries + 1, type(e).__name__,
                )
                time.sleep(backoff_seconds * (attempt + 1))
    raise last_exc


class BasePlanner(ABC):
    """Abstract interface for LLM-based strategy proposal generation."""

    @abstractmethod
    def generate_proposals(
        self,
        prompt: str,
        n: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Send a structured prompt to the LLM and parse JSON responses.

        Returns:
            List of dicts, each with at least: fast_window, slow_window,
            reasoning, confidence, regime_characteristic_used.
        """
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if this planner has valid credentials."""
        ...


class GeminiPlanner(BasePlanner):
    """Google Gemini implementation via google-generativeai SDK."""

    def __init__(self):
        self._api_key = os.getenv("GOOGLE_API_KEY", "")
        self._model_name = config.llm.model
        self._temperature = config.llm.temperature
        self._model = None

    def is_available(self) -> bool:
        return _looks_like_valid_key(self._api_key)

    def _get_model(self):
        if self._model is None:
            import google.generativeai as genai
            genai.configure(api_key=self._api_key)
            self._model = genai.GenerativeModel(
                model_name=self._model_name,
                generation_config={"temperature": self._temperature},
            )
        return self._model

    def generate_proposals(self, prompt: str, n: int = 5) -> List[Dict[str, Any]]:
        model = self._get_model()
        response = _call_with_retry(
            lambda: model.generate_content(prompt), config.llm.max_retries
        )

        text = response.text.strip()
        return self._parse_json_response(text, n)

    def _parse_json_response(self, text: str, n: int) -> List[Dict[str, Any]]:
        """Extract JSON array from LLM response text."""
        # Try to find JSON array in response
        start = text.find("[")
        end = text.rfind("]")
        if start != -1 and end != -1:
            try:
                proposals = json.loads(text[start : end + 1])
                if isinstance(proposals, list):
                    return proposals[:n]
            except json.JSONDecodeError:
                pass

        # Try single JSON object
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1:
            try:
                obj = json.loads(text[start : end + 1])
                if isinstance(obj, dict):
                    return [obj]
            except json.JSONDecodeError:
                pass

        logger.warning("Could not parse LLM response as JSON")
        return []


class LangChainPlanner(BasePlanner):
    """LangChain + Gemini implementation for structured output."""

    def __init__(self):
        self._api_key = os.getenv("GOOGLE_API_KEY", "")
        self._model_name = config.llm.model
        self._temperature = config.llm.temperature

    def is_available(self) -> bool:
        if not _looks_like_valid_key(self._api_key):
            return False
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI  # noqa: F401
            return True
        except ImportError:
            return False

    def generate_proposals(self, prompt: str, n: int = 5) -> List[Dict[str, Any]]:
        from langchain_google_genai import ChatGoogleGenerativeAI

        llm = ChatGoogleGenerativeAI(
            model=self._model_name,
            temperature=self._temperature,
            max_retries=config.llm.max_retries,
        )
        response = llm.invoke(prompt)
        text = response.content if hasattr(response, "content") else str(response)
        return GeminiPlanner._parse_json_response(None, text, n)


class OpenAIPlanner(BasePlanner):
    """OpenAI-compatible implementation.

    Talks to any server that exposes the chat-completions API: OpenAI itself,
    vLLM, LiteLLM, OpenRouter, Ollama (`/v1`), etc. Endpoint and model come
    from config.yaml (`llm.base_url`, `llm.model`, `llm.api_key_env`) with env
    overrides AGENTQUANT_LLM_BASE_URL and the named api-key env var.
    """

    def __init__(self):
        self._base_url = self._resolve_base_url()
        self._api_key = self._resolve_api_key()
        self._model_name = self._resolve_model()

    def _resolve_base_url(self) -> Optional[str]:
        base_url = os.getenv("AGENTQUANT_LLM_BASE_URL") or config.llm.base_url
        if not base_url and config.llm.provider == "ollama":
            base_url = _OLLAMA_BASE_URL
        return base_url or None

    def _resolve_api_key(self) -> str:
        """The configured api-key env var wins; fall back to OPENAI_API_KEY."""
        env_var = config.llm.api_key_env
        if env_var:
            key = os.getenv(env_var, "")
            if key:
                return key
        return os.getenv("OPENAI_API_KEY", "")

    def _resolve_model(self) -> str:
        model = config.llm.model
        # Sensible defaults when the model was left at the Gemini default.
        if model.startswith("gemini-"):
            if config.llm.provider == "ollama":
                logger.info(
                    "llm.model is a Gemini id; defaulting Ollama planner to '%s'. "
                    "Set llm.model to your served model.",
                    _OLLAMA_DEFAULT_MODEL,
                )
                return _OLLAMA_DEFAULT_MODEL
            logger.info(
                "llm.model is a Gemini id; defaulting OpenAI planner to '%s'. "
                "Set llm.model for a custom endpoint.",
                _OPENAI_DEFAULT_MODEL,
            )
            return _OPENAI_DEFAULT_MODEL
        return model

    def is_available(self) -> bool:
        try:
            import openai  # noqa: F401
        except ImportError:
            return False
        # Local OpenAI-compatible servers often accept any (or no) key, so a
        # configured base_url makes this planner available on its own.
        if self._base_url:
            return True
        return _looks_like_valid_key(self._api_key)

    def generate_proposals(self, prompt: str, n: int = 5) -> List[Dict[str, Any]]:
        import openai

        client = openai.OpenAI(api_key=self._api_key or "not-set", base_url=self._base_url)
        response = _call_with_retry(
            lambda: client.chat.completions.create(
                model=self._model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=config.llm.temperature,
            ),
            config.llm.max_retries,
        )
        text = response.choices[0].message.content or ""
        return GeminiPlanner._parse_json_response(None, text, n)


class ClaudePlanner(BasePlanner):
    """Anthropic Claude implementation for users with an Anthropic key."""

    def __init__(self):
        self._api_key = os.getenv("ANTHROPIC_API_KEY", "")
        self._model_name = (
            os.getenv("AGENTQUANT_CLAUDE_MODEL")
            or (config.llm.model if config.llm.provider == "claude" else config.llm.claude_model)
        )

    def is_available(self) -> bool:
        if not _looks_like_valid_key(self._api_key):
            return False
        try:
            import anthropic  # noqa: F401
            return True
        except ImportError:
            return False

    def generate_proposals(self, prompt: str, n: int = 5) -> List[Dict[str, Any]]:
        import anthropic

        client = anthropic.Anthropic(api_key=self._api_key)
        response = _call_with_retry(
            lambda: client.messages.create(
                model=self._model_name,
                max_tokens=4096,
                temperature=config.llm.temperature,
                messages=[{"role": "user", "content": prompt}],
            ),
            config.llm.max_retries,
        )
        text = "".join(block.text for block in response.content if hasattr(block, "text"))
        return GeminiPlanner._parse_json_response(None, text, n)


class FallbackPlanner(BasePlanner):
    """No-LLM fallback — always returns empty (caller uses grid search)."""

    def is_available(self) -> bool:
        return True

    def generate_proposals(self, prompt: str, n: int = 5) -> List[Dict[str, Any]]:
        logger.info("FallbackPlanner: no LLM available, returning empty proposals.")
        return []


def create_planner(provider: Optional[str] = None) -> BasePlanner:
    """
    Factory: create the appropriate planner based on config or override.

    Priority: LangChain Gemini > raw Gemini > OpenAI > Fallback.
    Providers "openai" and "ollama" both route to OpenAIPlanner, which honours
    llm.base_url (any OpenAI-compatible endpoint).
    """
    provider = provider or config.llm.provider

    planners = {
        "gemini": [LangChainPlanner, GeminiPlanner],
        "openai": [OpenAIPlanner],
        "claude": [ClaudePlanner],
        "ollama": [OpenAIPlanner],  # Ollama exposes an OpenAI-compatible /v1 API
    }

    candidates = planners.get(provider, [GeminiPlanner, OpenAIPlanner, ClaudePlanner])

    for planner_cls in candidates:
        planner = planner_cls()
        if planner.is_available():
            logger.info("Using %s as LLM planner.", planner_cls.__name__)
            return planner

    logger.warning("No LLM planner available. Using FallbackPlanner (grid search only).")
    return FallbackPlanner()
