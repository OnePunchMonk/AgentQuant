"""Tests: agent runner entry point (src/agent/runner.py).

Source-level checks only: importing the runner pulls in the full agent graph,
so these tests parse the module instead of executing it.
"""
import ast
from pathlib import Path

RUNNER = Path(__file__).parent.parent / "src" / "agent" / "runner.py"


def _tree():
    return ast.parse(RUNNER.read_text())


def test_load_dotenv_runs_before_config_import():
    tree = _tree()
    dotenv_pos = config_pos = None
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            func = node.value.func
            if isinstance(func, ast.Name) and func.id == "load_dotenv":
                dotenv_pos = node.lineno
        if isinstance(node, ast.ImportFrom) and node.module == "src.utils.config":
            config_pos = node.lineno
    assert dotenv_pos is not None, "runner must call load_dotenv()"
    assert config_pos is not None, "runner must import config"
    assert dotenv_pos < config_pos, "load_dotenv() must run before the config import"


def test_runner_iterates_all_configured_strategies():
    source = RUNNER.read_text()
    assert "config.strategies[0]" not in source
    tree = _tree()
    loops = [n for n in ast.walk(tree) if isinstance(n, ast.For)]
    assert any("strateg" in ast.unparse(n.iter) for n in loops), \
        "main() must loop over the configured strategies"


def test_best_result_is_labelled_unvalidated_without_gate():
    source = RUNNER.read_text()
    assert "unvalidated" in source.lower()
    assert "BEST RESULT:" not in source.replace("BEST RESULT (unvalidated", "")
