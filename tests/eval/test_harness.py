"""Smoke tests for hippo.eval.harness (previously 0% covered)."""

from __future__ import annotations

import json

from hippo.eval import harness


def _write_results(path, agents):
    path.write_text(json.dumps({"agents": agents}), encoding="utf-8")
    return str(path)


def _task(task_id, agent_id, success, **kw):
    return {"task_id": task_id, "agent_id": agent_id, "success": success, **kw}


def test_run_fusion_returns_expected_keys():
    out = harness.run_fusion("Pipeline parallelism splits layers across devices.")
    assert {"verdict", "reason", "rule_pass", "rule_fail"} <= out.keys()
    assert isinstance(out["rule_pass"], list)
    assert isinstance(out["rule_fail"], list)


def test_run_fusion_missing_ref_file_is_ignored(tmp_path):
    out = harness.run_fusion("some text", ref_file=str(tmp_path / "missing.txt"))
    assert "verdict" in out


def test_run_matrix_empty_results(tmp_path):
    f = _write_results(tmp_path / "r.json", [])
    assert harness.run_matrix(f) == {"error": "No results found"}


def test_run_matrix_scores_per_agent(tmp_path):
    agents = [
        {"name": "a", "results": [
            _task("t1", "a", True, tokens_used=100, steps=3, time_seconds=1.0),
            _task("t2", "a", False, tokens_used=200, steps=5, time_seconds=2.0),
            _task("t3", "a", True, tokens_used=120, steps=4, time_seconds=1.5),
        ]},
        {"name": "b", "results": [
            _task("t1", "b", True, tokens_used=80, steps=2, time_seconds=0.8),
            _task("t2", "b", True, tokens_used=90, steps=2, time_seconds=0.9),
            _task("t3", "b", False, tokens_used=300, steps=9, time_seconds=3.0),
        ]},
    ]
    out = harness.run_matrix(_write_results(tmp_path / "r.json", agents))
    assert set(out["scores"]) == {"a", "b"}
    assert out["dimensions"] == harness.DIMENSIONS
    for vec in out["scores"].values():
        assert len(vec) == len(harness.DIMENSIONS)


def test_run_full_without_results_file():
    out = harness.run_full("text only")
    assert "fusion" in out and "matrix" not in out


def test_main_prints_help_without_command(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["harness"])
    harness.main()
    assert "Evaluation harness" in capsys.readouterr().out


def test_main_fusion_outputs_json(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["harness", "fusion", "--text", "hello world"])
    harness.main()
    assert "verdict" in json.loads(capsys.readouterr().out)
