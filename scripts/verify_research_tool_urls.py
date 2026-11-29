#!/usr/bin/env python3
"""Validate literature-discovery tool output against tests/fixtures/test_urls.json (#22).

Default mode checks fixture shape only (offline, CI-friendly). Pass --live to
fetch each URL with fetch_and_extract_content (requires network).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "test_urls.json"
RESULT_KEYS = {"url", "title", "text", "authors", "published_date", "relevance_score", "error"}


def _load_fixture() -> list[dict]:
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    urls = data.get("urls")
    if not isinstance(urls, list) or not urls:
        raise SystemExit(f"{FIXTURE}: missing non-empty 'urls' list")
    return urls


def _check_result(entry: dict, result: dict) -> list[str]:
    errors: list[str] = []
    missing = RESULT_KEYS - set(result)
    if missing:
        errors.append(f"missing keys: {sorted(missing)}")
    if result.get("error") is not None:
        errors.append(f"tool error: {result['error']}")
        return errors
    if not (result.get("title") or result.get("text")):
        errors.append("empty title and text on success path")
    if entry.get("query") and result.get("relevance_score") is None:
        errors.append("query supplied but relevance_score is null")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Perform real HTTP fetches (slow; not for default CI).")
    args = parser.parse_args(argv)
    entries = _load_fixture()
    failures = 0

    if not args.live:
        for entry in entries:
            if not entry.get("url"):
                print(f"FAIL: entry missing url: {entry!r}")
                failures += 1
        print(f"Fixture OK: {len(entries)} URLs listed in {FIXTURE.relative_to(ROOT)}")
        print("Dry run only. Re-run with --live to verify fetch_and_extract_content against the network.")
        return 1 if failures else 0

    sys.path.insert(0, str(ROOT))
    from src.agent.tools.content_extraction import fetch_and_extract_content

    for entry in entries:
        url = entry["url"]
        query = entry.get("query", "")
        result = fetch_and_extract_content(url, query=query)
        problems = _check_result(entry, result)
        if problems:
            failures += 1
            print(f"FAIL {url}")
            for p in problems:
                print(f"  - {p}")
        else:
            title = (result.get("title") or "")[:60]
            print(f"OK   {url} -> {title!r}")

    print(f"\n{len(entries) - failures}/{len(entries)} URLs passed live verification.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
