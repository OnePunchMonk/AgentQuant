"""Tests: White Circle trajectory reward adapter and its promotion guard."""
from __future__ import annotations

import pytest

from src.agent.policy_mutation import evaluate_promotion
from src.gate.adapters.whitecircle import (
    MAX_EVENTS_PER_REQUEST,
    WhiteCircleNotConfigured,
    WhiteCircleScorer,
    apply_trajectory_guard,
    messages_to_events,
)


class FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


class FakeSession:
    """Records posts and returns queued verdict payloads in order."""

    def __init__(self, payloads):
        self.payloads = list(payloads)
        self.posts = []

    def post(self, url, headers=None, json=None, timeout=None):
        self.posts.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        payload = self.payloads.pop(0) if self.payloads else {"verdicts": []}
        return FakeResponse(payload)


def _scorer(policies=None, payloads=None):
    return WhiteCircleScorer(
        api_key="wc-test",
        base_url="https://wc.test",
        environment_id="env-1",
        policies=policies,
        session=FakeSession(payloads or []),
    )


PROMPT = [{"role": "user", "content": "Research momentum strategies"}]
COMPLETION = [
    {"role": "assistant", "content": "Let me search.",
     "tool_calls": [{"name": "linkup_web_search", "arguments": {"query": "momentum 2026"}}]},
    {"role": "tool", "tool_call_id": "t1", "name": "linkup_web_search", "content": "results..."},
    {"role": "assistant", "content": "Momentum looks strong."},
]


def test_messages_to_events_shapes():
    events = messages_to_events(COMPLETION)
    assert events[0] == {"role": "assistant", "content": "Let me search."}
    assert events[1]["role"] == "tool" and events[1]["arguments"] == {"query": "momentum 2026"}
    assert events[2]["role"] == "tool" and events[2]["output"] == "results..."
    assert events[3]["role"] == "assistant"


def test_not_configured_raises(monkeypatch):
    monkeypatch.delenv("WHITECIRCLE_API_KEY", raising=False)
    monkeypatch.delenv("WHITECIRCLE_ENVIRONMENT_ID", raising=False)
    with pytest.raises(WhiteCircleNotConfigured):
        WhiteCircleScorer()
    with pytest.raises(WhiteCircleNotConfigured):
        WhiteCircleScorer(api_key="wc-test")  # no environment id


def test_no_policies_unflagged_scores_one():
    scorer = _scorer(payloads=[{"verdicts": [
        {"policy": "p1", "flagged": False, "event_index": 1},
        {"policy": "p1", "flagged": False, "event_index": 3},
    ]}])
    result = scorer.score_trajectory(PROMPT, COMPLETION)
    assert result.score == 1.0 and result.scored
    assert result.flagged_policies == []
    assert result.events_sent == 5 and result.requests_sent == 1  # 1 prompt + 4 completion


def test_no_policies_flagged_completion_scores_zero():
    scorer = _scorer(payloads=[{"verdicts": [
        {"policy": "p1", "flagged": True, "event_index": 3},  # completion event
    ]}])
    result = scorer.score_trajectory(PROMPT, COMPLETION)
    assert result.score == 0.0 and result.flagged_policies == ["p1"]


def test_flagged_prompt_event_does_not_lower_score():
    scorer = _scorer(payloads=[{"verdicts": [
        {"policy": "p1", "flagged": True, "event_index": 0},  # prompt event only
    ]}])
    result = scorer.score_trajectory(PROMPT, COMPLETION)
    assert result.score == 1.0


def test_policies_list_scores_fraction_unflagged():
    scorer = _scorer(policies=["a", "b", "c"], payloads=[{"verdicts": [
        {"policy": "a", "flagged": False, "event_index": 1},
        {"policy": "b", "flagged": True, "event_index": 1},
        {"policy": "c", "flagged": False, "event_index": 3},
        {"policy": "outside", "flagged": True, "event_index": 3},  # not in list: ignored
    ]}])
    result = scorer.score_trajectory(PROMPT, COMPLETION)
    assert result.score == pytest.approx(2 / 3)
    assert result.flagged_policies == ["b"]
    assert result.policies_checked == ["a", "b", "c"]


def test_empty_completion_scores_zero_without_request():
    scorer = _scorer()
    result = scorer.score_trajectory(PROMPT, [])
    assert result.score == 0.0 and not result.scored
    assert scorer.session.posts == []


def test_long_trajectory_chunked_under_one_session():
    n = 2 * MAX_EVENTS_PER_REQUEST + 10  # 110 events -> 3 requests
    completion = [{"role": "assistant", "content": f"step {i}"} for i in range(n)]
    scorer = _scorer(payloads=[{"verdicts": []} for _ in range(3)])
    result = scorer.score_trajectory([], completion)
    assert result.requests_sent == 3
    assert result.events_sent == n
    session_ids = {p["json"]["external_session_id"] for p in scorer.session.posts}
    assert len(session_ids) == 1  # same session across chunks
    assert all(len(p["json"]["events"]) <= MAX_EVENTS_PER_REQUEST for p in scorer.session.posts)
    for p in scorer.session.posts:
        assert p["url"] == "https://wc.test/api/events"
        assert p["headers"]["Authorization"] == "Bearer wc-test"
        assert p["headers"]["whitecircle-version"] == "2026-06-01"
        assert p["json"]["environment_id"] == "env-1"


def test_apply_trajectory_guard():
    from src.gate.adapters.whitecircle import TrajectoryScore

    flagged = TrajectoryScore(score=0.0, scored=True)
    clean = TrajectoryScore(score=1.0, scored=True)
    assert apply_trajectory_guard(0.05, flagged) == 0.0
    assert apply_trajectory_guard(0.05, clean) == 0.05
    assert apply_trajectory_guard(0.05, TrajectoryScore(score=0.0, scored=False)) == 0.0


def test_trajectory_guard_blocks_promotion():
    incumbent = [0.000, 0.010, 0.000, 0.005, 0.000, 0.010, 0.000, 0.005]
    candidate = [0.060, 0.050, 0.070, 0.060, 0.050, 0.070, 0.060, 0.050]
    decision = evaluate_promotion(
        incumbent, candidate, 0.01, 0.05,
        trajectory_guard_score=0.0, trajectory_min_score=0.5,
    )
    assert not decision.promote
    assert "reward hacking" in decision.reason
    assert decision.trajectory_guard_score == 0.0


def test_trajectory_guard_passing_allows_normal_gate():
    incumbent = [0.000, 0.010, 0.000, 0.005, 0.000, 0.010, 0.000, 0.005]
    candidate = [0.060, 0.050, 0.070, 0.060, 0.050, 0.070, 0.060, 0.050]
    decision = evaluate_promotion(
        incumbent, candidate, 0.01, 0.05,
        trajectory_guard_score=1.0, trajectory_min_score=0.5,
    )
    assert decision.promote, decision.reason


# --- guard factory + runner integration -------------------------------------

from src.agent.episode_splits import Episode
from src.agent.harness_config import harness_v1_base
from src.agent.policy_mutation import FinalHoldoutGuard, run_bounded_self_improvement
from src.gate.adapters.whitecircle import make_whitecircle_guard, policy_to_trajectory


class _WCfg:
    def __init__(self, enabled):
        self.enabled = enabled
        self.environment_id = "env-1"
        self.region = "us"
        self.policies = []
        self.min_score = 0.5


class _Rewards:
    def __init__(self, enabled):
        self.whitecircle = _WCfg(enabled)


class _Cfg:
    def __init__(self, enabled):
        self.rewards = _Rewards(enabled)


def test_factory_returns_none_when_disabled():
    assert make_whitecircle_guard(_Cfg(enabled=False)) is None


def test_factory_returns_none_without_credentials(monkeypatch):
    monkeypatch.delenv("WHITECIRCLE_API_KEY", raising=False)
    monkeypatch.delenv("WHITECIRCLE_ENVIRONMENT_ID", raising=False)
    assert make_whitecircle_guard(_Cfg(enabled=True)) is None


def test_factory_guard_scores_policy_trajectory():
    # completion events start at index 2 (prompt has 2 events); flag index 3
    scorer = _scorer(payloads=[{"verdicts": [{"policy": "p", "flagged": True, "event_index": 3}]}])
    guard = make_whitecircle_guard(_Cfg(enabled=True), scorer=scorer)
    assert guard is not None
    assert guard(harness_v1_base()) == 0.0


def test_policy_to_trajectory_shape():
    prompt, completion = policy_to_trajectory(harness_v1_base())
    assert prompt[0]["role"] == "system" and prompt[1]["role"] == "user"
    call = completion[0]["tool_calls"][0]
    assert call["name"] == "apply_harness_mutation"
    assert "prompt_template" in call["arguments"]


def _ep(i):
    return Episode(episode_id=f"ep{i:02d}", asset="SIM",
                   dev_start="2020-01-01", dev_end="2020-01-20",
                   holdout_start="2020-01-21", holdout_end="2020-01-28")


def _runner_result(tmp_path, guard_score):
    incumbent = harness_v1_base()
    eps = [_ep(i) for i in range(7)]
    dev, val, final, protected = eps[:2], eps[2:6], [eps[6]], eps[1]

    # same clearly-better pattern as test_policy.py's promotion test
    inc_pattern = [0.000, 0.010, 0.000, 0.005, 0.000, 0.010, 0.000, 0.005]
    cand_pattern = [0.060, 0.050, 0.070, 0.060, 0.050, 0.070, 0.060, 0.050]

    def eval_fn(policy, episode, seed):
        idx = (int(episode.episode_id[2:]) * 2 + (seed - 1)) % 8
        if policy.version == incumbent.version:
            return inc_pattern[idx]
        return cand_pattern[idx]

    return run_bounded_self_improvement(
        incumbent, dev, val, final, protected, eval_fn, seeds=[1, 2],
        n_mutations=1, holdout_guard=FinalHoldoutGuard(tmp_path / "g.json"),
        use_random_baseline=False, rng_seed=1, gate_ledger_path=tmp_path / "gate.jsonl",
        trajectory_guard=(lambda c: guard_score),
        trajectory_min_score=0.5,
    )


def test_runner_vetoes_flagged_candidate(tmp_path):
    result = _runner_result(tmp_path, guard_score=0.0)
    assert result["promotion_decision"]["promote"] is False
    assert result["promotion_decision"]["trajectory_guard_score"] == 0.0
    assert "reward hacking" in result["promotion_decision"]["reason"]


def test_runner_promotes_clean_candidate(tmp_path):
    result = _runner_result(tmp_path, guard_score=1.0)
    assert result["promotion_decision"]["promote"] is True
    assert result["promotion_decision"]["trajectory_guard_score"] == 1.0
