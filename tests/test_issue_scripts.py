"""Smoke tests for repository scripts tied to open issues."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True, text=True)


def test_verify_research_tool_urls_dry_run():
    proc = _run([sys.executable, "scripts/verify_research_tool_urls.py"])
    assert "Dry run only" in proc.stdout


def test_benchmark_hypothesis_techniques_writes_artifacts(tmp_path):
    json_out = tmp_path / "hypothesis.json"
    md_out = tmp_path / "hypothesis.md"
    _run([
        sys.executable,
        "scripts/benchmark_hypothesis_techniques.py",
        "--regimes",
        "LowVol-Bull",
        "housing_credit_crisis",
        "--json-out",
        str(json_out),
        "--md-out",
        str(md_out),
    ])
    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert data["evidence_tier"] == "fixture_demo"
    assert len(data["rows"]) == 8
    assert md_out.read_text(encoding="utf-8").startswith("# Hypothesis agent")


def test_export_research_memo_writes_bundle_and_memo(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTQUANT_RUNS_DIR", str(tmp_path / "runs"))
    bundle_dir = tmp_path / "bundles"
    memo_dir = tmp_path / "memos"
    proc = _run([
        sys.executable,
        "scripts/export_research_memo.py",
        "--episodes",
        "4",
        "--n-mutations",
        "1",
        "--seeds",
        "1",
        "--bundle-dir",
        str(bundle_dir),
        "--out-dir",
        str(memo_dir),
    ])
    assert "Episode run_id=" in proc.stdout
    bundles = list(bundle_dir.glob("*.json"))
    assert len(bundles) == 1
    assert (memo_dir / f"{bundles[0].stem}.md").exists()
    assert (memo_dir / f"{bundles[0].stem}.html").exists()

    replay = _run([
        sys.executable,
        "scripts/export_research_memo.py",
        "--replay",
        str(bundles[0]),
        "--out-dir",
        str(tmp_path / "replay"),
    ])
    assert "Replayed bundle" in replay.stdout


def test_oos_headline_benchmark_writes_summary(tmp_path):
    json_out = tmp_path / "oos.json"
    md_out = tmp_path / "oos.md"
    _run([
        sys.executable,
        "scripts/oos_headline_benchmark.py",
        "--seeds",
        "1",
        "2",
        "--episodes",
        "2",
        "--json-out",
        str(json_out),
        "--md-out",
        str(md_out),
    ])
    report = json.loads(json_out.read_text(encoding="utf-8"))
    assert report["summary"]
    assert "fixed" in report["summary"] or len(report["summary"]) >= 1
