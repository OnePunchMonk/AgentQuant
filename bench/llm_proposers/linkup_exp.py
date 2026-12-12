"""Universe proposer loop with Linkup Rewind news as context.

Rewind is searched as of the end of the search window (2026-06-11), so no
holdout-period news can leak into the prompt. The same snippets go to every model.
"""
import json, os, sys
from pathlib import Path
import requests
import run_universe as u
import run_bench as rb

HERE = Path(__file__).resolve().parent
AS_OF = "2026-06-11"
QUERIES = ["S&P 500 stock market outlook", "Apple Microsoft Nvidia Amazon Alphabet Meta Broadcom Costco Netflix Tesla stock news"]

def load_key():
    key = os.environ.get("LINKUP_REWIND_API_KEY")  # Linkup Training platform key
    if not key:
        raise SystemExit("set LINKUP_REWIND_API_KEY to your Linkup Rewind key")
    return key

def rewind_context():
    key = load_key()
    snippets = []
    for q in QUERIES:
        r = requests.post("https://wc-rewind.rl.linkup.so/v1/rewind/search",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json={"query": q, "as_of": AS_OF}, timeout=60)
        r.raise_for_status()
        for p in r.json().get("results", [])[:4]:
            snippets.append(f"[{p.get('valid_from')}] {p.get('name')}\n{(p.get('content') or '')[:600]}")
    return "\n\n".join(snippets)

CONTEXT = rewind_context()
(HERE / "linkup_context.txt").write_text(CONTEXT)
_base_prompt = u.prompt
def prompt_with_news(history):
    return _base_prompt(history).replace(
        "Your previous proposals",
        f"News available as of {AS_OF} (no later news is available to you):\n{CONTEXT}\n\nYour previous proposals")
u.prompt = prompt_with_news

models = sys.argv[1:]
out = {"as_of": AS_OF, "queries": QUERIES, "baselines": u.baselines(), "runs": []}
for m in models:
    res = u.run_model(m)
    out["runs"].append(res)
    print(json.dumps({k: v for k, v in res.items() if k != "raw_tail"}, default=str), flush=True)
(HERE / "linkup_results.json").write_text(json.dumps(out, indent=1, default=str))
print("WROTE")
