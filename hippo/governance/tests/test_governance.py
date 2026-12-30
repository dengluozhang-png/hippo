"""Hippo Governance Layer 测试."""

import hashlib
import importlib
import json
import os
import sys
from pathlib import Path

import pytest

import hippo.governance as gov_module
from hippo.governance import GENESIS_HASH, Governance, StakeLevel, verify_chain


@pytest.fixture
def gov(tmp_path):
    """每个测试用独立的 audit_dir 和 approved 文件."""
    audit_dir = tmp_path / "audit"
    approved_file = tmp_path / "approved.json"
    os.environ["HIPPO_GOVERNANCE_APPROVED"] = str(approved_file)
    os.environ["HIPPO_GOVERNANCE_AUDIT_DIR"] = str(audit_dir)
    importlib.reload(gov_module)
    return gov_module.Governance()


class TestStakeGate:
    """R1: stake gate 测试."""

    def test_low_stake_auto_approved(self, gov):
        d = gov.check("read", {"path": "/tmp/test.txt"})
        assert d.allowed is True
        assert d.stake == StakeLevel.LOW

    def test_medium_stake_allowed(self, gov):
        d = gov.check("write", {"path": "/tmp/test.txt", "content": "hi"})
        assert d.allowed is True
        assert d.stake == StakeLevel.MEDIUM

    def test_high_stake_blocked(self, gov):
        d = gov.check("delete", {"path": "/tmp/important.txt"})
        assert d.allowed is False
        assert d.needs_human is True
        assert d.stake == StakeLevel.HIGH
        assert "requires human approval" in d.reason

    def test_critical_stake_blocked(self, gov):
        d = gov.check("modify_config", {"key": "secret", "value": "xxx"})
        assert d.allowed is False
        assert d.needs_human is True
        assert d.stake == StakeLevel.CRITICAL

    def test_unknown_operation_failsafe_high(self, gov):
        """熔炉#109 D4: 未知操作默认 HIGH（fail-safe），不是 MEDIUM."""
        d = gov.check("some_new_tool", {})
        assert d.allowed is False
        assert d.stake == StakeLevel.HIGH
        assert d.needs_human is True

    def test_approved_op_passes(self, gov):
        gov.approve("delete", {"path": "/tmp/safe.txt"})
        d = gov.check("delete", {"path": "/tmp/safe.txt"})
        assert d.allowed is True
        assert d.stake == StakeLevel.HIGH

    def test_different_args_still_blocked_after_approve(self, gov):
        gov.approve("delete", {"path": "/tmp/safe.txt"})
        d = gov.check("delete", {"path": "/etc/passwd"})
        assert d.allowed is False
        assert d.needs_human is True

    def test_cold_start_with_existing_approved_file(self, tmp_path, monkeypatch):
        """Regression: reloading with a pre-existing approved_ops.json must not raise NameError."""
        audit_dir = tmp_path / "audit"
        approved_file = tmp_path / "approved_ops.json"
        sig = gov_module._call_signature("delete", {"path": "/tmp/pre.txt"})
        approved_file.write_text(
            json.dumps({"approved": [f"delete:{sig}"]}),
            encoding="utf-8",
        )
        monkeypatch.setenv("HIPPO_GOVERNANCE_APPROVED", str(approved_file))
        monkeypatch.setenv("HIPPO_GOVERNANCE_AUDIT_DIR", str(audit_dir))
        reloaded = importlib.reload(gov_module)
        g = reloaded.Governance()
        d = g.check("delete", {"path": "/tmp/pre.txt"})
        assert d.allowed is True
        assert d.stake == reloaded.StakeLevel.HIGH


class TestAuditLog:
    """R2: audit log 测试."""

    def test_log_written(self, gov):
        gov.log("read", {"path": "/tmp/x"}, {"status": "ok"})
        files = list(gov.audit_dir.glob("*.jsonl"))
        assert len(files) == 1
        lines = files[0].read_text(encoding="utf-8").strip().split("\n")
        assert len(lines) == 1
        entry = json.loads(lines[0])
        assert entry["tool"] == "read"
        assert entry["stake"] == "low"
        assert "ts" in entry

    def test_multiple_logs_append(self, gov):
        gov.log("read", {"a": 1}, "r1")
        gov.log("write", {"b": 2}, "r2")
        gov.log("delete", {"c": 3}, "r3")
        files = list(gov.audit_dir.glob("*.jsonl"))
        lines = files[0].read_text(encoding="utf-8").strip().split("\n")
        assert len(lines) == 3
        assert json.loads(lines[0])["tool"] == "read"
        assert json.loads(lines[1])["tool"] == "write"
        assert json.loads(lines[2])["tool"] == "delete"

    def test_long_result_truncated(self, gov):
        long_result = "x" * 1000
        gov.log("read", {}, long_result)
        files = list(gov.audit_dir.glob("*.jsonl"))
        entry = json.loads(files[0].read_text(encoding="utf-8").strip())
        assert len(entry["result"]) <= 500

    def test_note_logged(self, gov):
        gov.log("write", {"k": "v"}, "ok", note="manual override")
        files = list(gov.audit_dir.glob("*.jsonl"))
        entry = json.loads(files[0].read_text(encoding="utf-8").strip())
        assert entry["note"] == "manual override"

    def test_chain_hash_present_full_sha256(self, gov):
        """审计日志必须有完整 64 位 SHA-256 链式 hash."""
        gov.log("read", {"a": 1}, "r1")
        gov.log("write", {"b": 2}, "r2")
        files = list(gov.audit_dir.glob("*.jsonl"))
        lines = files[0].read_text(encoding="utf-8").strip().split("\n")
        e1 = json.loads(lines[0])
        e2 = json.loads(lines[1])
        assert e1["prev_hash"] == GENESIS_HASH
        assert len(e1["this_hash"]) == 64
        assert e2["prev_hash"] == e1["this_hash"]
        assert len(e2["this_hash"]) == 64
        assert gov.verify_chain() == (True, None)

    def test_chain_continues_across_days_and_detects_tamper(self, tmp_path):
        audit_dir = tmp_path / "audit_days"
        audit_dir.mkdir()
        day1_file = audit_dir / "2020-01-01.jsonl"
        e1 = {
            "ts": "2020-01-01T00:00:00+00:00",
            "tool": "read",
            "args": "{}",
            "result": "ok",
            "stake": "low",
            "prev_hash": GENESIS_HASH,
        }
        e1["this_hash"] = hashlib.sha256(json.dumps(e1, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        day1_file.write_text(json.dumps(e1, ensure_ascii=False) + "\n", encoding="utf-8")

        g = Governance(audit_dir=audit_dir)
        g.log("write", {"x": 1}, "ok2")

        files = sorted(audit_dir.glob("*.jsonl"))
        assert len(files) == 2
        e2 = json.loads(files[1].read_text(encoding="utf-8").strip())
        assert e2["prev_hash"] == e1["this_hash"]
        assert verify_chain(audit_dir) == (True, None)

        # Tamper day 1 entry -> verify_chain fails.
        e1["result"] = "TAMPERED"
        day1_file.write_text(json.dumps(e1, ensure_ascii=False) + "\n", encoding="utf-8")
        ok, err = verify_chain(audit_dir)
        assert ok is False
        assert "2020-01-01.jsonl:1" in err

    def test_chain_hash_breaks_on_tamper(self, gov):
        gov.log("read", {}, "r1")
        gov.log("write", {}, "r2")
        gov.log("delete", {}, "r3")
        files = list(gov.audit_dir.glob("*.jsonl"))
        lines = files[0].read_text(encoding="utf-8").strip().split("\n")
        e1 = json.loads(lines[0])
        e2 = json.loads(lines[1])
        e1["result"] = "TAMPERED"
        tampered_hash = hashlib.sha256(
            json.dumps({k: v for k, v in e1.items() if k != "this_hash"}, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        assert tampered_hash != e1["this_hash"]
        assert e2["prev_hash"] == e1["this_hash"]
        assert e2["prev_hash"] != tampered_hash


class TestLoopGuard:
    """R3: loop guard 测试."""

    def test_no_false_positive_on_unique_calls(self, gov):
        for i in range(10):
            d = gov.check("read", {"path": f"/tmp/file_{i}.txt"})
            assert d.allowed is True

    def test_detects_identical_loop(self, gov):
        args = {"path": "/tmp/same.txt"}
        assert gov.check("read", args).allowed is True
        assert gov.check("read", args).allowed is True
        d = gov.check("read", args)
        assert d.allowed is False
        assert "Loop detected" in d.reason

    def test_different_args_no_loop(self, gov):
        for i in range(5):
            d = gov.check("read", {"path": f"/tmp/f{i}"})
            assert d.allowed is True

    def test_loop_clears_after_window(self, gov):
        args = {"x": 1}
        gov.check("read", args)
        gov.check("read", args)
        gov.check("read", args)
        for i in range(5):
            gov.check("read", {"x": i + 100})
        d = gov.check("read", args)
        assert d.allowed is True


class TestApprove:
    """白名单功能测试."""

    def test_approve_persists(self, gov):
        gov.approve("send_external", {"to": "safe@example.com"})
        approved_file = Path(os.environ["HIPPO_GOVERNANCE_APPROVED"])
        data = json.loads(approved_file.read_text(encoding="utf-8"))
        assert len(data["approved"]) == 1

    def test_approve_exact_args_only(self, gov):
        gov.approve("delete", {"path": "/tmp/a"})
        assert gov.check("delete", {"path": "/tmp/a"}).allowed is True
        assert gov.check("delete", {"path": "/tmp/b"}).allowed is False


class TestCoverageAndTrustAnchor:
    """P1: 覆盖声明 + 信任根声明测试."""

    def test_coverage_report_structure(self, gov):
        report = gov.coverage_report()
        assert "covered_operations" in report
        assert "covered_count" in report
        assert "unknown_operation_policy" in report
        assert "disclaimer" in report
        assert isinstance(report["covered_operations"], dict)
        assert report["covered_count"] == len(report["covered_operations"])

    def test_coverage_includes_known_ops(self, gov):
        report = gov.coverage_report()
        ops = report["covered_operations"]
        assert ops["read"] == "low"
        assert ops["write"] == "medium"
        assert ops["delete"] == "high"
        assert ops["modify_config"] == "critical"
        assert ops["exec"] == "critical"

    def test_coverage_failsafe_policy(self, gov):
        report = gov.coverage_report()
        assert "fail-safe" in report["unknown_operation_policy"]
        assert "NOT" in report["disclaimer"]

    def test_trust_anchor_set_and_get(self, gov):
        gov.set_trust_anchor("pytest-9.0.2 + python-3.14 + macOS-25.1")
        assert gov.get_trust_anchor() == "pytest-9.0.2 + python-3.14 + macOS-25.1"

    def test_trust_anchor_logged_to_audit(self, gov):
        gov.set_trust_anchor("test-anchor")
        files = list(gov.audit_dir.glob("*.jsonl"))
        lines = files[0].read_text(encoding="utf-8").strip().split("\n")
        entry = json.loads(lines[-1])
        assert entry["tool"] == "_internal_meta"
        assert "Trust anchor" in entry.get("note", "")

    def test_trust_anchor_default_none(self, gov):
        assert gov.get_trust_anchor() is None

    def test_trust_anchor_rejects_empty(self, gov):
        with pytest.raises(ValueError):
            gov.set_trust_anchor("")
        with pytest.raises(ValueError):
            gov.set_trust_anchor("   ")
        with pytest.raises(ValueError):
            gov.set_trust_anchor(None)


class TestIntegration:
    """集成测试：模拟一个完整的 dumb loop."""

    def test_dumb_loop_with_governance(self, gov):
        tools_to_call = [
            ("read", {"path": "/etc/config"}),
            ("write", {"path": "/tmp/out.txt", "content": "hello"}),
            ("search", {"query": "test"}),
        ]

        for tool, args in tools_to_call:
            d = gov.check(tool, args)
            assert d.allowed, f"{tool} should be allowed: {d.reason}"
            gov.log(tool, args, f"executed {tool}")

        files = list(gov.audit_dir.glob("*.jsonl"))
        lines = files[0].read_text(encoding="utf-8").strip().split("\n")
        assert len(lines) == 3

    def test_dumb_loop_blocks_dangerous(self, gov):
        d = gov.check("rotate_key", {"service": "prod"})
        assert d.allowed is False
        assert d.stake == StakeLevel.CRITICAL
        assert "requires human approval" in d.reason

    def test_dumb_loop_catches_infinite_loop(self, gov):
        args = {"query": "same thing"}
        for _ in range(2):
            gov.check("search", args)
        d = gov.check("search", args)
        assert d.allowed is False
        assert "Loop detected" in d.reason


class TestBridgeDeleteDisambiguation:
    """dsh-memory bridge delete disambiguation tests."""

    def test_semantic_delete_refuses_ambiguous_matches(self, tmp_path):
        bridge_dir = str(Path(__file__).resolve().parents[3] / "dsh-memory")
        if bridge_dir not in sys.path:
            sys.path.insert(0, bridge_dir)
        import hippo_bridge
        from hippo.embedding import VectorStore

        db_path = tmp_path / "mem.db"
        store = VectorStore(str(db_path), mode="sparse")
        try:
            r1 = hippo_bridge.execute(
                store,
                None,
                {"op": "store", "text": "用户偏好使用 Python 编写后端服务", "source": "user"},
            )
            r2 = hippo_bridge.execute(
                store,
                None,
                {"op": "store", "text": "用户偏好使用 Python 编写 CLI 工具", "source": "user"},
            )
            assert r1["ok"] and r2["ok"]

            # Bool id must be rejected.
            bad_id = hippo_bridge.execute(store, None, {"op": "delete", "id": True})
            assert bad_id["ok"] is False

            # Non-finite or negative ambiguity_margin must be rejected (never bypass guard).
            for bad_margin in (-1.0, float("nan"), float("inf"), True):
                res = hippo_bridge.execute(
                    store,
                    None,
                    {"op": "delete", "query": "用户偏好 Python", "ambiguity_margin": bad_margin},
                )
                assert res["ok"] is False

            # Invalid query/top_k/update id rejected cleanly.
            assert hippo_bridge.execute(store, None, {"op": "delete", "query": 123})["ok"] is False
            assert hippo_bridge.execute(store, None, {"op": "delete", "query": "Python", "top_k": True})["ok"] is False
            assert hippo_bridge.execute(store, None, {"op": "update", "id": True, "confidence": 0.9})["ok"] is False

            # Ambiguous semantic query must refuse blind deletion and return candidates.
            amb = hippo_bridge.execute(
                store,
                None,
                {"op": "delete", "query": "用户偏好 Python", "ambiguity_margin": 0.15},
            )
            assert amb["ok"] is False
            assert amb.get("ambiguous") is True
            assert len(amb["candidates"]) >= 2
            assert store.count() == 2

            # Explicit integer id deletes cleanly.
            deleted = hippo_bridge.execute(store, None, {"op": "delete", "id": r1["id"]})
            assert deleted["ok"] is True
            assert deleted["deleted_id"] == r1["id"]
            assert store.count() == 1
        finally:
            store.close()

    def test_approved_file_non_dict_deletion_and_short_hash_ignored(self, tmp_path, monkeypatch):
        approved_file = tmp_path / "approved.json"
        audit_dir = tmp_path / "audit"
        audit_dir.mkdir()
        monkeypatch.setenv("HIPPO_GOVERNANCE_APPROVED", str(approved_file))
        monkeypatch.setenv("HIPPO_GOVERNANCE_AUDIT_DIR", str(audit_dir))
        reloaded = importlib.reload(gov_module)
        g = reloaded.Governance(audit_dir=audit_dir)

        # Non-dict JSON must not crash _load_approved().
        approved_file.write_text("[]", encoding="utf-8")
        assert g.check("delete", {"path": "/tmp/x"}).allowed is False

        # Deleting approved file clears cache cleanly.
        sig = reloaded._call_signature("delete", {"path": "/tmp/x"})
        approved_file.write_text(json.dumps({"approved": [f"delete:{sig}"]}), encoding="utf-8")
        assert g.check("delete", {"path": "/tmp/x"}).allowed is True
        approved_file.unlink()
        assert g.check("delete", {"path": "/tmp/x"}).allowed is False

        # Short non-64-hex hash in prior audit file is ignored instead of chaining onto invalid hash.
        (audit_dir / "2020-01-01.jsonl").write_text(json.dumps({"this_hash": "short"}) + "\n", encoding="utf-8")
        assert reloaded._last_hash_in_dir(audit_dir) == GENESIS_HASH

