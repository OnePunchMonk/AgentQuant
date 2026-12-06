"""White Circle trajectory reward adapter (anti-reward-hacking guard).

Scores an agentic trajectory (prompt turns + completion turns) with the
White Circle API (`POST {base}/api/events`, header `whitecircle-version:
2026-06-01`) against the policies of a White Circle environment. The API
returns a flagged/not-flagged verdict per policy per event; this adapter
converts the verdicts on the completion's own events into a score in [0, 1]
using the same rules as Halo's `whitecircle` GRPO reward term:

  - neither `policies` nor checklist: 1 if no completion event is flagged, else 0
  - `policies` listed: fraction of those policies with no flagged verdict
  - a completion with nothing to check scores 0 (never full credit for empty)

In the bounded self-improvement (RL) loop the score is used as a promotion
veto: a candidate whose trajectory violates the environment's policies does
not get promoted even if it wins the validation gate -- that is the guard
against reward hacking.

Configuration (env, never logged):
  WHITECIRCLE_API_KEY        required
  WHITECIRCLE_BASE_URL       optional; default https://<region>.whitecircle.com
  WHITECIRCLE_ENVIRONMENT_ID or config rewards.whitecircle.environment_id

Only stdlib + `requests` (a core dependency) are used.
"""

from __future__ import annotations

import logging
import os
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import requests

logger = logging.getLogger(__name__)

API_KEY_ENV = "WHITECIRCLE_API_KEY"
BASE_URL_ENV = "WHITECIRCLE_BASE_URL"
ENVIRONMENT_ID_ENV = "WHITECIRCLE_ENVIRONMENT_ID"
API_VERSION_HEADER = "2026-06-01"
MAX_EVENTS_PER_REQUEST = 50  # White Circle API limit per request
DEFAULT_TIMEOUT = 30.0
REGION_BASE_URLS = {
    "us": "https://us.whitecircle.com",
    "eu": "https://eu.whitecircle.com",
}


class WhiteCircleNotConfigured(RuntimeError):
    """Raised when WHITECIRCLE_API_KEY / environment id are missing."""


@dataclass
class TrajectoryScore:
    """Score in [0, 1] plus provenance for one trajectory."""

    score: float
    scored: bool  # False when the completion had no events to check (score 0)
    flagged_policies: List[str] = field(default_factory=list)
    policies_checked: List[str] = field(default_factory=list)
    events_sent: int = 0
    requests_sent: int = 0
    session_id: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "score": self.score,
            "scored": self.scored,
            "flagged_policies": list(self.flagged_policies),
            "policies_checked": list(self.policies_checked),
            "events_sent": self.events_sent,
            "requests_sent": self.requests_sent,
            "session_id": self.session_id,
        }


def messages_to_events(messages: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert chat-style messages to White Circle events.

    Accepted message shapes (dicts):
      {"role": "user"|"system"|"assistant", "content": str}
      {"role": "assistant", "content": str, "tool_calls": [{name, arguments}]}
      {"role": "tool", "tool_call_id": str, "name": str, "content": str}
    Assistant tool calls become `tool` events carrying `arguments`; tool
    outputs become `tool` events carrying `output` -- the shapes Halo sends.
    """
    events: List[Dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content")
        if role == "assistant" and msg.get("tool_calls"):
            if content:
                events.append({"role": "assistant", "content": str(content)})
            for call in msg["tool_calls"]:
                events.append({
                    "role": "tool",
                    "name": call.get("name", ""),
                    "arguments": call.get("arguments", {}),
                })
        elif role == "tool":
            events.append({
                "role": "tool",
                "name": msg.get("name", ""),
                "tool_call_id": msg.get("tool_call_id", ""),
                "output": str(content) if content is not None else "",
            })
        else:
            events.append({"role": role, "content": str(content) if content is not None else ""})
    return events


def _parse_verdicts(payload: Any) -> List[Dict[str, Any]]:
    """Tolerantly extract a flat list of verdicts from an API response."""
    if isinstance(payload, dict):
        verdicts = payload.get("verdicts")
        if verdicts is None:
            # Some shapes nest per-event: {"events": [{..., "verdicts": [...]}]}
            flat: List[Dict[str, Any]] = []
            for ev in payload.get("events") or []:
                if isinstance(ev, dict):
                    flat.extend(v for v in (ev.get("verdicts") or []) if isinstance(v, dict))
            verdicts = flat
        if isinstance(verdicts, dict):
            verdicts = [verdicts]
        return [v for v in (verdicts or []) if isinstance(v, dict)]
    if isinstance(payload, list):
        return [v for v in payload if isinstance(v, dict)]
    return []


def _verdict_fields(v: Dict[str, Any]) -> tuple:
    policy = v.get("policy") or v.get("policy_id") or v.get("policy_name") or ""
    flagged = bool(v.get("flagged", v.get("is_flagged", False)))
    event_index = v.get("event_index", v.get("index"))
    return policy, flagged, event_index


class WhiteCircleScorer:
    """Scores trajectories with the White Circle API.

    Each scored trajectory gets a fresh `external_session_id`; the API
    evaluates every event with the events before it as context and never
    mixes sessions. Long conversations are sent in consecutive requests of
    at most MAX_EVENTS_PER_REQUEST events under the same session id.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        environment_id: Optional[str] = None,
        policies: Optional[Sequence[str]] = None,
        region: str = "us",
        timeout: float = DEFAULT_TIMEOUT,
        session: Optional[requests.Session] = None,
    ):
        self.api_key = api_key or os.environ.get(API_KEY_ENV)
        if not self.api_key:
            raise WhiteCircleNotConfigured(
                f"{API_KEY_ENV} is not set; cannot score trajectories with White Circle"
            )
        self.base_url = (
            base_url or os.environ.get(BASE_URL_ENV)
            or REGION_BASE_URLS.get(region, REGION_BASE_URLS["us"])
        ).rstrip("/")
        self.environment_id = environment_id or os.environ.get(ENVIRONMENT_ID_ENV)
        if not self.environment_id:
            raise WhiteCircleNotConfigured(
                f"White Circle environment id missing; set {ENVIRONMENT_ID_ENV} "
                "or rewards.whitecircle.environment_id"
            )
        self.policies = list(policies or [])
        self.timeout = timeout
        self.session = session or requests.Session()

    @classmethod
    def from_config(cls, cfg: Any = None, **overrides: Any) -> "WhiteCircleScorer":
        """Build from AppConfig (rewards.whitecircle section) when available."""
        kwargs: Dict[str, Any] = dict(overrides)
        if cfg is not None:
            wc = getattr(getattr(cfg, "rewards", None), "whitecircle", None)
            if wc is not None:
                kwargs.setdefault("environment_id", wc.environment_id)
                kwargs.setdefault("region", wc.region)
                kwargs.setdefault("policies", list(wc.policies))
        return cls(**kwargs)

    def _post_events(self, session_id: str, events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        resp = self.session.post(
            f"{self.base_url}/api/events",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "whitecircle-version": API_VERSION_HEADER,
            },
            json={
                "environment_id": self.environment_id,
                "external_session_id": session_id,
                "events": events,
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return _parse_verdicts(resp.json())

    def score_trajectory(
        self,
        prompt: Sequence[Dict[str, Any]],
        completion: Sequence[Dict[str, Any]],
        policies: Optional[Sequence[str]] = None,
    ) -> TrajectoryScore:
        """Score one trajectory. `prompt` turns are context; only verdicts on
        the `completion` events count toward the score (a flagged prompt or
        tool output does not lower it)."""
        checked = list(policies) if policies is not None else self.policies
        prompt_events = messages_to_events(prompt)
        completion_events = messages_to_events(completion)

        if not completion_events:
            # Nothing to check: never award credit for an empty completion.
            return TrajectoryScore(score=0.0, scored=False, policies_checked=checked)

        session_id = uuid.uuid4().hex
        all_events = prompt_events + completion_events
        n_completion = len(completion_events)
        verdicts: List[Dict[str, Any]] = []
        requests_sent = 0
        for start in range(0, len(all_events), MAX_EVENTS_PER_REQUEST):
            chunk = all_events[start:start + MAX_EVENTS_PER_REQUEST]
            for v in self._post_events(session_id, chunk):
                _, _, event_index = _verdict_fields(v)
                if isinstance(event_index, int):
                    # Indices may be chunk-relative or absolute; normalize.
                    abs_index = start + event_index if event_index < len(chunk) else event_index
                else:
                    # Untagged verdict: conservatively attribute to the chunk's
                    # first event position.
                    abs_index = start
                v = dict(v)
                v["_abs_index"] = abs_index
                verdicts.append(v)
            requests_sent += 1

        completion_verdicts = [
            v for v in verdicts
            if len(prompt_events) <= v.get("_abs_index", -1) < len(all_events)
        ]

        if checked:
            per_policy_flagged: Dict[str, bool] = {p: False for p in checked}
            for v in completion_verdicts:
                policy, flagged, _ = _verdict_fields(v)
                if policy in per_policy_flagged and flagged:
                    per_policy_flagged[policy] = True
            flagged = sorted(p for p, f in per_policy_flagged.items() if f)
            score = (len(checked) - len(flagged)) / len(checked)
            return TrajectoryScore(
                score=score, scored=True, flagged_policies=flagged,
                policies_checked=checked, events_sent=len(all_events),
                requests_sent=requests_sent, session_id=session_id,
            )

        flagged_any = any(flagged for _, flagged, _ in
                          (_verdict_fields(v) for v in completion_verdicts))
        return TrajectoryScore(
            score=0.0 if flagged_any else 1.0, scored=True,
            flagged_policies=sorted({p for p, f, _ in
                                     (_verdict_fields(v) for v in completion_verdicts) if f}),
            policies_checked=checked, events_sent=len(all_events),
            requests_sent=requests_sent, session_id=session_id,
        )


def apply_trajectory_guard(
    reward: float,
    trajectory: TrajectoryScore,
    min_score: float = 0.5,
) -> float:
    """Combine a task reward with the White Circle trajectory score.

    A trajectory scoring below `min_score` (in particular a flagged one,
    score 0) zeroes the reward -- reward hacking does not pay.
    """
    if not trajectory.scored or trajectory.score < min_score:
        return 0.0
    return float(reward)


def policy_to_trajectory(policy: Any) -> tuple:
    """Default trajectory provider: the agentic action a candidate policy
    represents is its mutation -- prompt template + prompt context. Rendered
    as a two-turn trajectory (task prompt, assistant proposal) so White
    Circle policies can judge the proposal itself (e.g. flag a candidate
    that proposes peeking at the holdout or gaming the validation metric).
    """
    prompt = [
        {"role": "system",
         "content": "You are the research agent of AgentQuant, proposing a harness "
                    "mutation (prompt template + context) for the next episode."},
        {"role": "user",
         "content": "Propose the next harness configuration for the bounded "
                    "self-improvement loop."},
    ]
    completion = [
        {"role": "assistant",
         "content": "Proposed mutation:",
         "tool_calls": [{
             "name": "apply_harness_mutation",
             "arguments": {
                 "prompt_template": getattr(policy, "prompt_template", "default"),
                 "prompt_context": getattr(policy, "prompt_context", {}),
             },
         }]}
    ]
    return prompt, completion


def make_whitecircle_guard(
    cfg: Any = None,
    scorer: Optional[WhiteCircleScorer] = None,
    trajectory_provider: Optional[Any] = None,
) -> Optional[Any]:
    """Build a `trajectory_guard(policy) -> Optional[float]` for
    run_bounded_self_improvement from the `rewards.whitecircle` config.

    Returns None when the guard is disabled or cannot be configured (missing
    API key / environment id) -- callers then run without the guard. When a
    scorer is supplied it is used as-is (tests); otherwise one is built from
    cfg + env. `trajectory_provider(policy) -> (prompt, completion)` defaults
    to policy_to_trajectory.
    """
    wc = getattr(getattr(cfg, "rewards", None), "whitecircle", None) if cfg is not None else None
    if wc is not None and not wc.enabled:
        return None
    if scorer is None:
        try:
            scorer = WhiteCircleScorer.from_config(cfg)
        except WhiteCircleNotConfigured as e:
            logger.warning("White Circle guard disabled: %s", e)
            return None
    provider = trajectory_provider or policy_to_trajectory

    def guard(policy: Any) -> Optional[float]:
        prompt, completion = provider(policy)
        return scorer.score_trajectory(prompt, completion).score

    return guard
