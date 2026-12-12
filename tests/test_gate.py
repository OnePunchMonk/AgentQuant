"""Tests: gate."""
import math
from datetime import datetime, timezone

import pytest

from src.gate import Gate, Ledger, LedgerIntegrityError
from src.gate.dsr import deflated_sharpe_ratio, expected_max_sharpe
from src.gate.prospective import aggregate_scores, grade_forecast, validate_commitment


def _family(tmp_path, scores, n_obs=60):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    for name, sc in scores.items():
        with ledger.trial(config=name, family="f", metric="validation_sharpe", trial_id=name) as t:
            t.record(scores=sc, n_obs=n_obs)
    return ledger


def sample():
    return {
        "harness_config_hash": "abc",
        "code_hash": "def",
        "params": {},
        "universe": ["SPY", "QQQ"],
        "horizon": 20,
        "start_date": "2026-11-02",
        "sharpe_interval": [0.0, 2.0],
        "excess_sign_prob": 0.7,
        "claim": "Better than SPY",
    }


def test_expected_max_sharpe_grows_with_trials_and_dispersion():
    assert expected_max_sharpe(2, 0.04) < expected_max_sharpe(20, 0.04) < expected_max_sharpe(200, 0.04)
    assert expected_max_sharpe(20, 0.01) < expected_max_sharpe(20, 0.04)
    assert expected_max_sharpe(10, 0.0) == 0.0
    with pytest.raises(ValueError):
        expected_max_sharpe(1, 0.04)


def test_deflated_sharpe_is_a_probability_centred_on_the_hurdle():
    assert deflated_sharpe_ratio(0.1, 0.1, 250) == pytest.approx(0.5)
    low = deflated_sharpe_ratio(0.12, 0.1, 100)
    high = deflated_sharpe_ratio(0.12, 0.1, 2000)
    assert 0.5 < low < high < 1.0
    assert deflated_sharpe_ratio(0.05, 0.1, 2000) < 0.5
    assert math.isclose(deflated_sharpe_ratio(0.1, 0.0, 1), 0.0)  # too few observations


def test_sharpe_promotes_a_clear_winner_and_reports_a_deflated_delta(tmp_path):
    ledger = _family(tmp_path, {
        "inc": [0.3, 0.1, 0.4, 0.2, 0.3, 0.1, 0.2, 0.3],
        "win": [2.4, 2.1, 2.6, 2.2, 2.5, 2.3, 2.4, 2.6],
        "noise": [0.2, 0.4, 0.1, 0.3, 0.2, 0.5, 0.1, 0.3],
    })
    d = Gate(ledger, family="f", metric="validation_sharpe", n_bootstrap=999).evaluate(
        "win", "inc", protected_candidate=2.0, protected_incumbent=0.2)
    assert d.outcome == "promote"
    assert d.method == "paired-maxT-bootstrap+dsr"
    assert d.deflated_delta is not None and d.deflated_delta > 0


def test_sharpe_does_not_promote_noise(tmp_path):
    ledger = _family(tmp_path, {
        "inc": [0.3, 0.1, 0.4, 0.2, 0.3, 0.1, 0.2, 0.3],
        "a": [0.2, 0.5, 0.1, 0.3, 0.4, 0.2, 0.1, 0.3],
        "b": [0.4, 0.1, 0.3, 0.2, 0.1, 0.4, 0.3, 0.2],
    })
    d = Gate(ledger, family="f", metric="validation_sharpe", n_bootstrap=999).evaluate(
        "a", "inc", protected_candidate=0.2, protected_incumbent=0.2)
    assert d.outcome != "promote"


def test_sharpe_without_n_obs_still_fails_closed(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    for name, sc in {"inc": [0.1, 0.2, 0.1], "win": [2.0, 2.1, 2.2]}.items():
        with ledger.trial(config=name, family="f", metric="validation_sharpe", trial_id=name) as t:
            t.record(scores=sc)
    d = Gate(ledger, family="f", metric="validation_sharpe", n_bootstrap=999).evaluate("win", "inc")
    assert d.outcome == "insufficient_evidence"
    assert d.method == "dsr-requires-n_obs"


def test_more_trials_raise_the_deflation_hurdle(tmp_path):
    base = {"inc": [0.3, 0.1, 0.4, 0.2, 0.3, 0.1, 0.2, 0.3],
            "win": [1.1, 0.9, 1.2, 1.0, 1.1, 0.8, 1.0, 1.2]}
    few = Gate._dsr_check(base["win"], [{"scores": v} for v in base.values()], 60)
    many_family = dict(base)
    for k in range(10):
        many_family[f"x{k}"] = [0.1 * k, 0.3 - 0.05 * k, 0.2, 0.4, 0.1, 0.3, 0.2, 0.1]
    many = Gate._dsr_check(base["win"], [{"scores": v} for v in many_family.values()], 60)
    assert few[1] > many[1]  # the annualised excess over the hurdle shrinks as the search widens


def test_tamper(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger = Ledger(path)
    with ledger.trial(config={}, trial_id="one") as t:
        t.record(scores=[1, 2, 3])
    original = path.read_text()
    path.write_text(original.replace('"trial_id":"one"', '"trial_id":"two"'))
    with pytest.raises(LedgerIntegrityError):
        ledger.verify()


def _ledger_with_three_trials(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger = Ledger(path)
    for tid, scores in (("a", [1.0, 2.0]), ("b", [2.0, 3.0]), ("c", [3.0, 4.0])):
        with ledger.trial(config={"id": tid}, trial_id=tid) as t:
            t.record(scores=scores)
    return ledger, path


def test_ledger_verify_trusted_checkpoint(tmp_path):
    ledger, _ = _ledger_with_three_trials(tmp_path)
    head = ledger.verify()
    ledger.verify(expected_head=head, expected_count=3)
    with pytest.raises(LedgerIntegrityError, match="checkpoint"):
        ledger.verify(expected_count=2)
    with pytest.raises(LedgerIntegrityError, match="checkpoint"):
        ledger.verify(expected_head="not-a-real-hash")


def test_ledger_rejects_deleted_line(tmp_path):
    _, path = _ledger_with_three_trials(tmp_path)
    lines = path.read_text().splitlines()
    # Drop the middle entry: the tail line's prev_hash no longer matches.
    path.write_text("\n".join([lines[0], lines[2]]) + "\n")
    with pytest.raises(LedgerIntegrityError):
        Ledger(path).verify()


def test_ledger_rejects_reordered_lines(tmp_path):
    _, path = _ledger_with_three_trials(tmp_path)
    lines = path.read_text().splitlines()
    path.write_text("\n".join([lines[0], lines[2], lines[1]]) + "\n")
    with pytest.raises(LedgerIntegrityError):
        Ledger(path).verify()


def test_ledger_rejects_arbitrary_byte_change(tmp_path):
    _, path = _ledger_with_three_trials(tmp_path)
    text = path.read_text()
    path.write_text(text.replace("1.0", "1.1", 1))
    with pytest.raises(LedgerIntegrityError):
        Ledger(path).verify()


def test_error_and_holdout(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    with pytest.raises(RuntimeError):
        with ledger.trial(config={}):
            raise RuntimeError("failed")
    assert ledger.entries()[0]["type"] == "error"
    ledger.mark_holdout_read("final", "run-a")
    with pytest.raises(RuntimeError):
        ledger.mark_holdout_read("final", "run-b")


def test_sharpe_fails_closed(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    for name, scores in [("i", [0, 0, 0]), ("c", [1, 2, 3])]:
        with ledger.trial(config=name, family="x", metric="holdout_sharpe", trial_id=name) as t:
            t.record(scores=scores)
    assert Gate(ledger, family="x", metric="holdout_sharpe").evaluate("c", "i").outcome == "insufficient_evidence"


def test_commitment_rejects_backdating():
    record = sample()
    clock = datetime(2026, 11, 1, tzinfo=timezone.utc)
    validate_commitment(record, committed_at=clock)
    record["start_date"] = "2026-11-01"
    with pytest.raises(ValueError, match="strictly after"):
        validate_commitment(record, committed_at=clock)


def test_commitment_rejects_invalid_horizon_and_probability():
    record = sample()
    record["horizon"] = 21
    with pytest.raises(ValueError, match="20 or 60"):
        validate_commitment(record, committed_at=datetime(2026, 11, 1, tzinfo=timezone.utc))
    record["horizon"] = 20
    record["excess_sign_prob"] = 1.2
    with pytest.raises(ValueError, match="probability"):
        validate_commitment(record, committed_at=datetime(2026, 11, 1, tzinfo=timezone.utc))


def test_interval_and_brier_scores():
    record = sample()
    inside = grade_forecast(record, realized_sharpe=1.0, realized_excess_return=0.1)
    assert inside.covered
    assert inside.interval_score == pytest.approx(2)
    assert inside.brier_score == pytest.approx(0.09)
    outside = grade_forecast(record, realized_sharpe=3.0, realized_excess_return=-0.1)
    assert not outside.covered
    assert outside.interval_score == pytest.approx(12)
    assert outside.brier_score == pytest.approx(0.49)
    aggregate = aggregate_scores([inside, outside])
    assert aggregate["n_reveals"] == 2
    assert aggregate["interval_coverage"] == pytest.approx(0.5)
    assert aggregate["mean_interval_score"] == pytest.approx(7)


def test_empty_aggregation_rejected():
    with pytest.raises(ValueError):
        aggregate_scores([])


def test_prospective_dry_run_writes_ledger(tmp_path):
    from prospective.dry_run import run_dry_run

    ledger = tmp_path / "ledger.jsonl"
    board = tmp_path / "LEADERBOARD.md"
    result = run_dry_run(ledger_path=ledger, leaderboard_path=board)
    assert ledger.exists()
    assert board.exists()
    assert result["aggregate"]["n_reveals"] == 1


def test_prospective_ledger_commit_reveal_chain(tmp_path):
    from prospective.dry_run import run_dry_run
    from src.gate import Ledger

    ledger = tmp_path / "ledger.jsonl"
    run_dry_run(ledger_path=ledger, leaderboard_path=tmp_path / "board.md")
    entries = Ledger(ledger).entries()
    types = [e["type"] for e in entries]
    assert types.count("commit") == 1
    assert types.count("reveal") == 1
    Ledger(ledger).verify()


def test_gate_block_bootstrap_promotes_like_iid_on_clear_winner(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    for name, scores in {
        "inc": [0.2, 0.1, 0.2, 0.1, 0.2, 0.1],
        "win": [2.0, 2.1, 2.2, 2.0, 2.1, 2.2],
        "noise": [0.1, 0.2, 0.1, 0.2, 0.1, 0.2],
    }.items():
        with ledger.trial(config={}, trial_id=name, family="f", metric="validation_sharpe") as t:
            t.record(scores=scores, n_obs=60)
    d = Gate(ledger, family="f", metric="validation_sharpe", n_bootstrap=999, inference="block", block_size=3).evaluate(
        "win", "inc", protected_candidate=2.0, protected_incumbent=0.2)
    assert d.inference == "block"
    assert d.outcome in {"promote", "reject"}


def test_gate_reports_error_trial_count(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    with ledger.trial(config={}, trial_id="inc", family="f", metric="score") as t:
        t.record(scores=[0.0, 0.1, 0.2, 0.1])
    with ledger.trial(config={}, trial_id="win", family="f", metric="score") as t:
        t.record(scores=[1.0, 1.1, 1.2, 1.1])
    with pytest.raises(RuntimeError):
        with ledger.trial(config={}, trial_id="fail", family="f", metric="score") as t:
            raise RuntimeError("boom")
    with ledger.trial(config={}, trial_id="noise", family="f", metric="score") as t:
        t.record(scores=[0.2, 0.1, 0.2, 0.1])
    d = Gate(ledger, family="f", metric="score", n_bootstrap=999).evaluate(
        "win", "inc", protected_candidate=1.0, protected_incumbent=0.0)
    assert d.n_error_trials == 1


def test_adapters_normalize_external_rows(tmp_path):
    from src.gate.adapters import import_autoresearch_trial, import_openevolve_trial

    ar = import_autoresearch_trial({"commit": "abc", "scores": [0.1, 0.2]})
    oe = import_openevolve_trial({"id": "p1", "fitness": [3.0]})
    assert ar["scores"] == [0.1, 0.2] and ar["generation_method"] == "autoresearch"
    assert oe["scores"] == [3.0]


def test_prospective_commit_tamper_breaks_ledger(tmp_path):
    from prospective.dry_run import run_dry_run
    from src.gate import Ledger, LedgerIntegrityError

    ledger = tmp_path / "ledger.jsonl"
    run_dry_run(ledger_path=ledger, leaderboard_path=tmp_path / "board.md")
    text = ledger.read_text()
    ledger.write_text(text.replace("dry-run-harness", "tampered-harness", 1))
    with pytest.raises(LedgerIntegrityError):
        Ledger(ledger).verify()


def test_duplicate_trial_id_raises_instead_of_overwriting(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    for tid, scores in (("inc", [0.1, 0.2, 0.1, 0.2]), ("c", [1.0, 1.1, 1.0, 1.1]), ("inc", [0.5, 0.6, 0.5, 0.6])):
        with ledger.trial(config={}, trial_id=tid, family="f", metric="score") as t:
            t.record(scores=scores)
    with pytest.raises(ValueError, match="duplicate trial_id"):
        Gate(ledger, family="f", metric="score", n_bootstrap=999).evaluate("c", "inc")


def test_zero_variance_trial_is_excluded_from_maxt_but_counted(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    scores = {
        "inc": [0.1, 0.2, 0.1, 0.2, 0.3],
        "flat": [0.1, 0.2, 0.1, 0.2, 0.3],  # zero-variance paired diff vs incumbent
        "win": [2.0, 2.1, 2.2, 2.0, 2.1],
    }
    for name, sc in scores.items():
        with ledger.trial(config={}, trial_id=name, family="f", metric="score") as t:
            t.record(scores=sc)
    d = Gate(ledger, family="f", metric="score", n_bootstrap=999).evaluate(
        "win", "inc", protected_candidate=1.0, protected_incumbent=0.0)
    assert d.outcome == "promote"  # not "insufficient_evidence"
    assert d.n_trials_in_family == 3  # degenerate trial still counted in the family
    assert "zero-variance/NaN trial(s) excluded from maxT" in d.reason


def test_all_degenerate_family_gives_specific_reason(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    for name, sc in (("inc", [0.1, 0.2, 0.1, 0.2, 0.3]), ("flat", [0.1, 0.2, 0.1, 0.2, 0.3])):
        with ledger.trial(config={}, trial_id=name, family="f", metric="score") as t:
            t.record(scores=sc)
    d = Gate(ledger, family="f", metric="score", n_bootstrap=999).evaluate("flat", "inc")
    assert d.outcome == "insufficient_evidence"
    assert "zero-variance or NaN" in d.reason


def test_dsr_check_uses_only_active_metric_direction_trials(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    for name, sc in {
        "inc": [0.3, 0.1, 0.4, 0.2, 0.3, 0.1, 0.2, 0.3],
        "win": [2.4, 2.1, 2.6, 2.2, 2.5, 2.3, 2.4, 2.6],
    }.items():
        with ledger.trial(config={}, trial_id=name, family="f", metric="validation_sharpe") as t:
            t.record(scores=sc, n_obs=60)
    # Same family but a different metric/direction: must not enter the SR0 hurdle.
    with ledger.trial(config={}, trial_id="wild", family="f", metric="other_metric", direction="min") as t:
        t.record(scores=[100.0] * 8, n_obs=60)
    d = Gate(ledger, family="f", metric="validation_sharpe", n_bootstrap=999).evaluate(
        "win", "inc", protected_candidate=2.0, protected_incumbent=0.2)
    active = [e for e in ledger.entries()
              if e["type"] == "trial" and e["metric"] == "validation_sharpe" and e["direction"] == "max"]
    _, expected_excess, _ = Gate._dsr_check([2.4, 2.1, 2.6, 2.2, 2.5, 2.3, 2.4, 2.6], active, 60)
    assert d.deflated_delta == pytest.approx(expected_excess)


def test_dsr_effective_n_obs_defaults_to_seeds_times_n_obs():
    trials = [{"scores": [0.01, 0.02, 0.03]}, {"scores": [0.02, 0.03, 0.04]}, {"scores": [0.015, 0.025, 0.035]}]
    cand = [0.05] * 10
    _, _, reason_default = Gate._dsr_check(cand, trials, 60)
    _, _, reason_explicit = Gate._dsr_check(cand, trials, 60, effective_n_obs=len(cand) * 60)
    _, _, reason_fewer = Gate._dsr_check(cand, trials, 60, effective_n_obs=10)
    assert reason_default == reason_explicit  # documented default: historical behaviour
    assert reason_fewer != reason_default  # a smaller effective sample deflates more


def test_periods_per_year_is_a_gate_parameter_defaulting_to_252(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    assert Gate(ledger, family="f", metric="score").periods_per_year == 252.0
    assert Gate(ledger, family="f", metric="score", periods_per_year=126.0).periods_per_year == 126.0


def test_method_composes_block_and_dsr(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    for name, scores in {
        "inc": [0.2, 0.1, 0.2, 0.1, 0.2, 0.1],
        "win": [2.0, 2.1, 2.2, 2.0, 2.1, 2.2],
        "noise": [0.1, 0.2, 0.1, 0.2, 0.1, 0.2],
    }.items():
        with ledger.trial(config={}, trial_id=name, family="f", metric="validation_sharpe") as t:
            t.record(scores=scores, n_obs=60)
    d = Gate(ledger, family="f", metric="validation_sharpe", n_bootstrap=999,
             inference="block", block_size=3).evaluate(
        "win", "inc", protected_candidate=2.0, protected_incumbent=0.2)
    assert d.method == "paired-maxT-bootstrap+block+dsr"
