"""P3 export: run or replay a bounded-self-improvement episode and write memo artifacts.

Also provides list/compare helpers over saved episode bundles (JSON only, no templates).
"""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Optional

from src.agent.episode_bundle import (
    DEFAULT_BUNDLE_DIR,
    DatasetIdentity,
    EpisodeBundle,
    capture_software_identity,
)
from src.agent.episode_report import compare_policies
from src.agent.episode_splits import DEFAULT_COST_BPS, build_episodes, synthetic_ohlcv
from src.agent.harness_config import harness_v1_base, resolve_effective_config
from src.agent.policy_eval import build_canonical_memory, episode_order_of, make_p2_eval_fn
from src.agent.policy_mutation import FinalHoldoutGuard, run_bounded_self_improvement
from src.agent.research_memo import build_research_memo
from src.agent.run_manifest import hash_ohlcv
from src.agent.search_arms import (
    derive_structured_failure,
    filter_visible_memory,
    run_frozen_agent_arm,
)
from src.utils.paths import RUNS_DIR

DEFAULT_MEMO_DIR = RUNS_DIR / "research_memos"
MemoFormat = Literal["all", "json", "json-only", "markdown", "html"]

_FORMAT_ALIASES = {"json-only": "json"}


def default_rerun_argv(argv: List[str]) -> str:
    return "agentquant export-memo " + " ".join(argv)


def _partition_episodes(episodes, n_episodes: int):
    if len(episodes) < 4:
        raise ValueError(f"need at least 4 episodes, got {len(episodes)} (requested {n_episodes})")
    return episodes[:2], [episodes[2]], [episodes[3]], episodes[1]


def memory_visible_at_decision(
    ohlcv,
    episodes,
    protected_episode,
    *,
    seeds: List[int],
    cost_bps: float,
    max_iterations: int,
    live: bool,
) -> List[dict]:
    policy = harness_v1_base()
    canonical = build_canonical_memory(
        ohlcv, episodes, policy, seed=seeds[0], max_iterations=max_iterations, cost_bps=cost_bps,
    )
    order = episode_order_of(episodes)
    stub = [{"episode_id": eid} for eid in canonical]
    visible_ids = {e["episode_id"] for e in filter_visible_memory(stub, protected_episode.episode_id, order)}
    rows: List[dict] = []
    for eid in sorted(visible_ids):
        for row in canonical.get(eid, []):
            rows.append({
                "episode_id": eid,
                "run_id": row.get("run_id"),
                "sharpe": row.get("sharpe"),
                "params": row.get("params"),
            })
    return rows


def _build_run_manifest(run_id: str, ohlcv, incumbent, episode_result: dict) -> dict:
    effective = resolve_effective_config(incumbent)
    return {
        "run_id": run_id,
        "config_hash": effective.config_hash,
        "data_hash": hash_ohlcv(ohlcv),
        "attempted_candidates": [
            {"mutation_id": r.get("mutation_id"), "diagnosis": r.get("diagnosis"), "patch": r.get("patch")}
            for r in episode_result.get("mutation_records", [])
        ],
        "promotion_family": episode_result.get("promotion_family"),
        "promotion_ledger_path": episode_result.get("promotion_ledger_path"),
    }


def policy_configs_for_memo(episode_result: dict) -> tuple[Optional[dict], Optional[dict]]:
    configs = episode_result.get("policy_configs") or {}
    incumbent_id = episode_result.get("incumbent_policy_id")
    selected_version = episode_result.get("selected_policy_version")
    by_version = episode_result.get("policy_id_by_version") or {}
    incumbent_cfg = configs.get(incumbent_id) if incumbent_id else None
    candidate_id = by_version.get(selected_version)
    candidate_cfg = configs.get(candidate_id) if candidate_id else None
    return incumbent_cfg, candidate_cfg


def normalize_format(fmt: str) -> set[str]:
    key = _FORMAT_ALIASES.get(fmt, fmt)
    if key == "all":
        return {"json", "markdown", "html"}
    if key in ("json", "markdown", "html"):
        return {key}
    raise ValueError(f"unknown format {fmt!r}; use all, json, json-only, markdown, or html")


def write_memo_outputs(
    run_id: str,
    memo: dict[str, str],
    out_dir: Path,
    fmt: MemoFormat = "all",
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    kinds = normalize_format(fmt)
    paths: dict[str, Path] = {}
    if "json" in kinds:
        path = out_dir / f"{run_id}_memo.json"
        path.write_text(memo["json"], encoding="utf-8")
        paths["json"] = path
    if "markdown" in kinds:
        path = out_dir / f"{run_id}.md"
        path.write_text(memo["markdown"], encoding="utf-8")
        paths["markdown"] = path
    if "html" in kinds:
        path = out_dir / f"{run_id}.html"
        path.write_text(memo["html"], encoding="utf-8")
        paths["html"] = path
    return paths


def build_memo_from_bundle(bundle: EpisodeBundle) -> dict[str, str]:
    incumbent_cfg, candidate_cfg = policy_configs_for_memo(bundle.episode_result)
    return build_research_memo(
        bundle.episode_result,
        run_manifest=bundle.run_manifest,
        memory_entries_visible=bundle.memory_entries_visible,
        used_final_holdout=bundle.used_final_holdout,
        evidence_tier=bundle.evidence_tier,
        rerun_command=bundle.rerun_command,
        incumbent_config=incumbent_cfg,
        candidate_config=candidate_cfg,
        data_access_requirements=bundle.data_access_requirements,
    )


def list_bundles(bundle_dir: Path | None = None) -> List[Dict[str, Any]]:
    """Summarize saved bundles under ``bundle_dir`` (default: DEFAULT_BUNDLE_DIR)."""
    directory = bundle_dir or DEFAULT_BUNDLE_DIR
    if not directory.is_dir():
        return []
    rows: List[Dict[str, Any]] = []
    for path in sorted(directory.glob("*.json")):
        try:
            bundle = EpisodeBundle.load(path)
        except (ValueError, json.JSONDecodeError, KeyError):
            rows.append({"path": str(path), "run_id": path.stem, "load_error": True})
            continue
        promo = bundle.episode_result.get("promotion_decision", {})
        rows.append({
            "path": str(path),
            "run_id": bundle.run_id,
            "bundle_version": bundle.bundle_version,
            "created_at": bundle.created_at,
            "evidence_tier": bundle.evidence_tier,
            "promoted": promo.get("promote"),
            "selected_policy_version": bundle.episode_result.get("selected_policy_version"),
            "data_hash": (bundle.dataset_identity or {}).get("data_hash"),
        })
    return rows


def compare_bundles(path_a: Path, path_b: Path) -> Dict[str, Any]:
    """Structured diff of two episode bundles (no agent execution)."""
    a = EpisodeBundle.load(path_a)
    b = EpisodeBundle.load(path_b)
    cfg_a_inc, cfg_a_cand = policy_configs_for_memo(a.episode_result)
    cfg_b_inc, cfg_b_cand = policy_configs_for_memo(b.episode_result)
    policy_diff_a = (
        compare_policies(cfg_a_inc, cfg_a_cand) if cfg_a_inc and cfg_a_cand else None
    )
    policy_diff_b = (
        compare_policies(cfg_b_inc, cfg_b_cand) if cfg_b_inc and cfg_b_cand else None
    )
    return {
        "bundle_a": {"path": str(path_a), "run_id": a.run_id, "bundle_version": a.bundle_version},
        "bundle_b": {"path": str(path_b), "run_id": b.run_id, "bundle_version": b.bundle_version},
        "evidence_tier": {"a": a.evidence_tier, "b": b.evidence_tier},
        "promotion": {
            "a": a.episode_result.get("promotion_decision"),
            "b": b.episode_result.get("promotion_decision"),
        },
        "selected_policy_version": {
            "a": a.episode_result.get("selected_policy_version"),
            "b": b.episode_result.get("selected_policy_version"),
        },
        "final_holdout_mean": {
            "a": a.episode_result.get("final_holdout_mean"),
            "b": b.episode_result.get("final_holdout_mean"),
        },
        "dataset_identity": {"a": a.dataset_identity, "b": b.dataset_identity},
        "policy_diff": {"a": policy_diff_a, "b": policy_diff_b},
        "n_mutations": {
            "a": len(a.episode_result.get("mutation_records", [])),
            "b": len(b.episode_result.get("mutation_records", [])),
        },
    }


def render_compare_markdown(diff: Dict[str, Any]) -> str:
    """Minimal markdown summary for pipelines that want a file, not HTML."""
    lines = [
        "# Episode bundle comparison",
        "",
        f"- **A**: `{diff['bundle_a']['run_id']}` ({diff['bundle_a']['path']})",
        f"- **B**: `{diff['bundle_b']['run_id']}` ({diff['bundle_b']['path']})",
        "",
        "## Promotion",
        f"- A promoted: {diff['promotion']['a'].get('promote') if diff['promotion']['a'] else None}",
        f"- B promoted: {diff['promotion']['b'].get('promote') if diff['promotion']['b'] else None}",
        "",
        "## Selected policy version",
        f"- A: {diff['selected_policy_version']['a']}",
        f"- B: {diff['selected_policy_version']['b']}",
        "",
        "## Final holdout mean",
        f"- A: {diff['final_holdout_mean']['a']}",
        f"- B: {diff['final_holdout_mean']['b']}",
        "",
        "## Evidence tier",
        f"- A: {diff['evidence_tier']['a']}",
        f"- B: {diff['evidence_tier']['b']}",
        "",
    ]
    for label, side in (("A", "a"), ("B", "b")):
        pdiff = diff["policy_diff"][side]
        if isinstance(pdiff, dict) and pdiff.get("changed_fields"):
            lines.append(f"## Policy diff ({label})")
            for key, vals in pdiff["changed_fields"].items():
                lines.append(f"- `{key}`: `{vals['a']}` → `{vals['b']}`")
            lines.append("")
    return "\n".join(lines)


def run_fixture_episode(
    *,
    n_episodes: int,
    ohlcv_seed: int,
    seeds: List[int],
    n_mutations: int,
    rng_seed: int,
    evidence_tier: str,
    live: bool,
    bundle_dir: Path,
    memo_dir: Path,
    memo_format: MemoFormat,
    rerun_argv: List[str],
) -> tuple[EpisodeBundle, dict[str, Path]]:
    ohlcv = synthetic_ohlcv(seed=ohlcv_seed)
    episodes = build_episodes(ohlcv, "SIM", n_episodes=n_episodes)
    dev, val, final_ep, protected = _partition_episodes(episodes, n_episodes)

    prior = run_frozen_agent_arm(ohlcv, episodes[0], seeds[0], DEFAULT_COST_BPS, live=live)
    structured_failures = derive_structured_failure(prior)

    incumbent = harness_v1_base()
    eval_fn = make_p2_eval_fn(
        ohlcv, episodes, memory_mode="normal", cost_bps=DEFAULT_COST_BPS,
        max_iterations=2, canonical_seed=seeds[0], live=live,
    )

    run_id = uuid.uuid4().hex[:12]
    gate_path = RUNS_DIR / f"gate_{run_id}.jsonl"
    holdout_guard_path = RUNS_DIR / f"holdout_guard_{run_id}.json"

    # Anti-reward-hacking trajectory guard: when rewards.whitecircle.enabled
    # is set in config, score the selected candidate's trajectory with the
    # White Circle API and veto promotion below min_score.
    from src.gate.adapters.whitecircle import make_whitecircle_guard
    from src.utils.config import load_config

    app_cfg = load_config()
    wc_cfg = app_cfg.rewards.whitecircle
    trajectory_guard = make_whitecircle_guard(app_cfg) if wc_cfg.enabled else None

    episode_result = run_bounded_self_improvement(
        incumbent, dev, val, final_ep, protected, eval_fn, seeds=seeds,
        n_mutations=n_mutations, holdout_guard=FinalHoldoutGuard(holdout_guard_path),
        use_random_baseline=False, rng_seed=rng_seed, structured_failures=structured_failures,
        gate_ledger_path=gate_path,
        trajectory_guard=trajectory_guard,
        trajectory_min_score=wc_cfg.min_score,
    )

    run_manifest = _build_run_manifest(run_id, ohlcv, incumbent, episode_result)
    memory_entries = memory_visible_at_decision(
        ohlcv, episodes, protected, seeds=seeds, cost_bps=DEFAULT_COST_BPS,
        max_iterations=2, live=live,
    )

    data_access = (
        "live LLM planner (requires API keys; AGENTQUANT_OFFLINE=0)"
        if live
        else "offline synthetic OHLCV only; FallbackPlanner unless --live is set"
    )
    rerun_command = default_rerun_argv(rerun_argv)

    bundle = EpisodeBundle(
        run_id=run_id,
        episode_result=episode_result,
        run_manifest=run_manifest,
        dataset_identity=DatasetIdentity(
            data_hash=hash_ohlcv(ohlcv),
            asset="SIM",
            n_episodes=n_episodes,
            splits_path=str(RUNS_DIR / "episode_splits.json"),
            source="synthetic" if not live else "synthetic+live_planner",
        ).to_dict(),
        software_identity=capture_software_identity(),
        memory_entries_visible=memory_entries,
        used_final_holdout=True,
        evidence_tier=evidence_tier,
        rerun_command=rerun_command,
        data_access_requirements=data_access,
    )
    bundle.save(directory=bundle_dir)

    incumbent_cfg, candidate_cfg = policy_configs_for_memo(episode_result)
    memo = build_research_memo(
        episode_result,
        run_manifest=run_manifest,
        memory_entries_visible=memory_entries,
        used_final_holdout=True,
        evidence_tier=evidence_tier,
        rerun_command=rerun_command,
        incumbent_config=incumbent_cfg,
        candidate_config=candidate_cfg,
        data_access_requirements=data_access,
    )
    paths = write_memo_outputs(run_id, memo, memo_dir, memo_format)
    return bundle, paths


def replay_bundle(path: Path, memo_dir: Path, memo_format: MemoFormat) -> dict[str, Path]:
    bundle = EpisodeBundle.load(path)
    memo = build_memo_from_bundle(bundle)
    return write_memo_outputs(bundle.run_id, memo, memo_dir, memo_format)


def build_export_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="export-memo", description="Export P3 research memos and episode bundles")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay", type=Path, help="Regenerate memos from a saved bundle JSON")
    mode.add_argument("--list", action="store_true", help="List bundles as JSON on stdout")
    mode.add_argument("--compare", nargs=2, metavar="BUNDLE", help="Compare two bundle JSON files")
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--ohlcv-seed", type=int, default=7)
    parser.add_argument("--seeds", type=int, nargs="*", default=[1, 2, 3])
    parser.add_argument("--n-mutations", type=int, default=3)
    parser.add_argument("--rng-seed", type=int, default=0)
    parser.add_argument(
        "--evidence-tier",
        choices=("fixture_demo", "measured_historical", "unverified_legacy"),
        default="fixture_demo",
    )
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_MEMO_DIR)
    parser.add_argument(
        "--format",
        choices=("all", "json", "json-only", "markdown", "html"),
        default="all",
        help="Memo outputs to write (json-only skips markdown and html)",
    )
    parser.add_argument(
        "--compare-out",
        type=Path,
        help="With --compare, also write a small markdown diff to this path",
    )
    return parser


def main(argv: Optional[Iterable[str]] = None) -> int:
    args = build_export_parser().parse_args(list(argv) if argv is not None else None)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    if args.list:
        print(json.dumps(list_bundles(args.bundle_dir), indent=2))
        return 0

    if args.compare:
        diff = compare_bundles(Path(args.compare[0]).resolve(), Path(args.compare[1]).resolve())
        print(json.dumps(diff, indent=2, default=str))
        if args.compare_out:
            args.compare_out.parent.mkdir(parents=True, exist_ok=True)
            args.compare_out.write_text(render_compare_markdown(diff), encoding="utf-8")
            print(f"Wrote {args.compare_out}")
        return 0

    memo_format: MemoFormat = args.format

    if args.replay:
        paths = replay_bundle(args.replay.resolve(), args.out_dir, memo_format)
        print(f"Replayed bundle {args.replay}")
        for kind, path in paths.items():
            print(f"  {kind}: {path}")
        return 0

    rerun_argv = [
        f"--episodes={args.episodes}",
        f"--ohlcv-seed={args.ohlcv_seed}",
        f"--n-mutations={args.n_mutations}",
        f"--rng-seed={args.rng_seed}",
        "--evidence-tier", args.evidence_tier,
        "--format", args.format,
    ]
    if args.live:
        rerun_argv.append("--live")
    rerun_argv.extend(["--seeds", *[str(s) for s in args.seeds]])

    bundle, paths = run_fixture_episode(
        n_episodes=args.episodes,
        ohlcv_seed=args.ohlcv_seed,
        seeds=list(args.seeds),
        n_mutations=args.n_mutations,
        rng_seed=args.rng_seed,
        evidence_tier=args.evidence_tier,
        live=args.live,
        bundle_dir=args.bundle_dir,
        memo_dir=args.out_dir,
        memo_format=memo_format,
        rerun_argv=rerun_argv,
    )
    print(f"Episode run_id={bundle.run_id} evidence_tier={args.evidence_tier}")
    print(f"Bundle: {args.bundle_dir / (bundle.run_id + '.json')}")
    for kind, path in paths.items():
        print(f"  {kind}: {path}")
    return 0
