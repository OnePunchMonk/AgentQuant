"""Tests: export_memo package CLI and helpers."""

from src.agent.episode_bundle import EpisodeBundle, capture_software_identity
from src.agent.export_memo import (
    build_export_parser,
    compare_bundles,
    list_bundles,
    normalize_format,
    render_compare_markdown,
    replay_bundle,
    run_fixture_episode,
    write_memo_outputs,
)
from tests.test_episode_artifacts import _minimal_bundle_result


def test_format_json_only():
    assert normalize_format("json-only") == {"json"}
    assert normalize_format("all") == {"json", "markdown", "html"}


def test_write_memo_outputs_respects_format(tmp_path):
    memo = {"json": "{}", "markdown": "# x", "html": "<p>x</p>"}
    paths = write_memo_outputs("rid", memo, tmp_path, "json-only")
    assert set(paths) == {"json"}
    assert not (tmp_path / "rid.md").exists()


def test_list_and_compare_bundles(tmp_path):
    a = EpisodeBundle(
        run_id="aaa",
        episode_result=_minimal_bundle_result(),
        run_manifest={"run_id": "aaa", "config_hash": "c1"},
        dataset_identity={"data_hash": "d1"},
        software_identity=capture_software_identity(),
        evidence_tier="fixture_demo",
    )
    b = EpisodeBundle(
        run_id="bbb",
        episode_result={**_minimal_bundle_result(), "selected_policy_version": "other"},
        run_manifest={"run_id": "bbb", "config_hash": "c2"},
        dataset_identity={"data_hash": "d2"},
        software_identity=capture_software_identity(),
        evidence_tier="fixture_demo",
    )
    pa, pb = a.save(tmp_path), b.save(tmp_path)
    listed = list_bundles(tmp_path)
    assert len(listed) == 2
    assert {r["run_id"] for r in listed} == {"aaa", "bbb"}

    diff = compare_bundles(pa, pb)
    assert diff["bundle_a"]["run_id"] == "aaa"
    md = render_compare_markdown(diff)
    assert "aaa" in md and "bbb" in md


def test_run_fixture_and_replay_json_only(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTQUANT_RUNS_DIR", str(tmp_path / "runs"))
    bundle_dir = tmp_path / "bundles"
    memo_dir = tmp_path / "memos"
    bundle, paths = run_fixture_episode(
        n_episodes=4,
        ohlcv_seed=3,
        seeds=[1],
        n_mutations=1,
        rng_seed=0,
        evidence_tier="fixture_demo",
        live=False,
        bundle_dir=bundle_dir,
        memo_dir=memo_dir,
        memo_format="json-only",
        rerun_argv=["--episodes=4", "--format", "json-only"],
    )
    assert paths.keys() == {"json"}
    again = replay_bundle(bundle_dir / f"{bundle.run_id}.json", memo_dir, "json-only")
    assert again["json"].exists()


def test_build_export_parser_compare_flags():
    p = build_export_parser()
    ns = p.parse_args(["--compare", "a.json", "b.json"])
    assert ns.compare == ["a.json", "b.json"]
