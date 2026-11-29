#!/usr/bin/env python3
"""Run one P2 episode (or replay a bundle) and export the P3 research memo (#28).

Default: offline fixture on synthetic OHLCV — full hypothesis -> evidence -> experiment
-> decision -> policy change -> holdout, as Markdown + HTML + JSON, plus a versioned
episode bundle for `--replay`.

Examples:
  python scripts/export_research_memo.py --episodes 4
  python scripts/export_research_memo.py --replay .agentquant/episode_bundles/<run_id>.json
"""

from __future__ import annotations

import argparse
import sys
import uuid
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agent.episode_bundle import (  # noqa: E402
    DEFAULT_BUNDLE_DIR,
    DatasetIdentity,
    EpisodeBundle,
    capture_software_identity,
)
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


def _rerun_command(argv: List[str]) -> str:
    rel = Path(__file__).relative_to(ROOT)
    return " ".join(["python", str(rel), *argv])


def _partition_episodes(episodes, n_episodes: int):
    if len(episodes) < 4:
        raise ValueError(f"need at least 4 episodes, got {len(episodes)} (requested {n_episodes})")
    dev = episodes[:2]
    val = [episodes[2]]
    final_ep = [episodes[3]]
    protected = episodes[1]
    return dev, val, final_ep, protected


def _memory_visible_at_decision(
    ohlcv,
    episodes,
    protected_episode,
    *,
    seeds: List[int],
    cost_bps: float,
    max_iterations: int,
    live: bool,
) -> List[dict]:
    """Rows visible under point-in-time memory rules at the protected episode."""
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


def _policy_configs_for_memo(episode_result: dict) -> tuple[Optional[dict], Optional[dict]]:
    configs = episode_result.get("policy_configs") or {}
    incumbent_id = episode_result.get("incumbent_policy_id")
    selected_version = episode_result.get("selected_policy_version")
    by_version = episode_result.get("policy_id_by_version") or {}
    incumbent_cfg = configs.get(incumbent_id) if incumbent_id else None
    candidate_id = by_version.get(selected_version)
    candidate_cfg = configs.get(candidate_id) if candidate_id else None
    return incumbent_cfg, candidate_cfg


def _write_outputs(run_id: str, memo: dict[str, str], out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "markdown": out_dir / f"{run_id}.md",
        "html": out_dir / f"{run_id}.html",
        "json": out_dir / f"{run_id}_memo.json",
    }
    paths["markdown"].write_text(memo["markdown"], encoding="utf-8")
    paths["html"].write_text(memo["html"], encoding="utf-8")
    paths["json"].write_text(memo["json"], encoding="utf-8")
    return paths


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
    argv_for_rerun: List[str],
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

    episode_result = run_bounded_self_improvement(
        incumbent, dev, val, final_ep, protected, eval_fn, seeds=seeds,
        n_mutations=n_mutations, holdout_guard=FinalHoldoutGuard(holdout_guard_path),
        use_random_baseline=False, rng_seed=rng_seed, structured_failures=structured_failures,
        gate_ledger_path=gate_path,
    )

    run_manifest = _build_run_manifest(run_id, ohlcv, incumbent, episode_result)
    memory_entries = _memory_visible_at_decision(
        ohlcv, episodes, protected, seeds=seeds, cost_bps=DEFAULT_COST_BPS,
        max_iterations=2, live=live,
    )

    data_access = (
        "live LLM planner (requires API keys; AGENTQUANT_OFFLINE=0)"
        if live
        else "offline synthetic OHLCV only; FallbackPlanner unless --live is set"
    )
    rerun_command = _rerun_command(argv_for_rerun)

    splits_path = str(RUNS_DIR / "episode_splits.json")
    bundle = EpisodeBundle(
        run_id=run_id,
        episode_result=episode_result,
        run_manifest=run_manifest,
        dataset_identity=DatasetIdentity(
            data_hash=hash_ohlcv(ohlcv),
            asset="SIM",
            n_episodes=n_episodes,
            splits_path=splits_path,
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

    incumbent_cfg, candidate_cfg = _policy_configs_for_memo(episode_result)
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
    paths = _write_outputs(run_id, memo, memo_dir)
    return bundle, paths


def replay_bundle(path: Path, memo_dir: Path) -> dict[str, Path]:
    bundle = EpisodeBundle.load(path)
    episode_result = bundle.episode_result
    incumbent_cfg, candidate_cfg = _policy_configs_for_memo(episode_result)
    memo = build_research_memo(
        episode_result,
        run_manifest=bundle.run_manifest,
        memory_entries_visible=bundle.memory_entries_visible,
        used_final_holdout=bundle.used_final_holdout,
        evidence_tier=bundle.evidence_tier,
        rerun_command=bundle.rerun_command,
        incumbent_config=incumbent_cfg,
        candidate_config=candidate_cfg,
        data_access_requirements=bundle.data_access_requirements,
    )
    return _write_outputs(bundle.run_id, memo, memo_dir)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, help="Regenerate memo files from a saved episode bundle JSON.")
    parser.add_argument("--episodes", type=int, default=4, help="Number of chronological episodes (min 4).")
    parser.add_argument("--ohlcv-seed", type=int, default=7)
    parser.add_argument("--seeds", type=int, nargs="*", default=[1, 2, 3])
    parser.add_argument("--n-mutations", type=int, default=3)
    parser.add_argument("--rng-seed", type=int, default=0)
    parser.add_argument(
        "--evidence-tier",
        choices=("fixture_demo", "measured_historical", "unverified_legacy"),
        default="fixture_demo",
    )
    parser.add_argument("--live", action="store_true", help="Use live LLM planner (requires API keys).")
    parser.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_MEMO_DIR)
    args = parser.parse_args(argv)

    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    if args.replay:
        paths = replay_bundle(args.replay.resolve(), args.out_dir)
        print(f"Replayed bundle {args.replay}")
        for kind, path in paths.items():
            print(f"  {kind}: {path}")
        return 0

    argv_for_rerun = [
        f"--episodes={args.episodes}",
        f"--ohlcv-seed={args.ohlcv_seed}",
        f"--n-mutations={args.n_mutations}",
        f"--rng-seed={args.rng_seed}",
        "--evidence-tier", args.evidence_tier,
    ]
    if args.live:
        argv_for_rerun.append("--live")
    argv_for_rerun.extend(["--seeds", *[str(s) for s in args.seeds]])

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
        argv_for_rerun=argv_for_rerun,
    )
    print(f"Episode run_id={bundle.run_id} evidence_tier={args.evidence_tier}")
    print(f"Bundle: {args.bundle_dir / (bundle.run_id + '.json')}")
    for kind, path in paths.items():
        print(f"  {kind}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
