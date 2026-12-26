"""
Hippo Governance Layer - dumb loop 治理三件套.

R1: stake gate(操作分级拦截)
R2: audit log(append-only 跨天续链 SHA-256 哈希链审计日志 — tamper-evident)
R3: loop guard(死循环检测+刹车)

用法(加到任何 dumb loop 里,3 行):

    from hippo.governance import Governance

    gov = Governance()
    for call in tool_calls:
        decision = gov.check(call.name, call.args)
        if not decision.allowed:
            continue
        result = execute(call)
        gov.log(call.name, call.args, result)

说明:
- 本地 SHA-256 哈希链提供 tamper-evident（防意外损坏/局部篡改检测），
  不能防止同 UID 恶意进程重写整个文件并重算哈希。
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from hippo.embedding.memory_safety import StakeLevel

GENESIS_HASH = "0" * 64

# Shield P2: 补充高危操作名
_EXTRA_HIGH_RISK = {
    "exec": StakeLevel.CRITICAL,
    "eval": StakeLevel.CRITICAL,
    "subprocess": StakeLevel.CRITICAL,
    "system": StakeLevel.CRITICAL,
    "shell": StakeLevel.CRITICAL,
    "popen": StakeLevel.CRITICAL,
}


def get_stake(operation: str) -> StakeLevel:
    """
    本地 get_stake, fail-safe 设计.

    熔炉#109 D4: 未知操作默认 HIGH(fail-safe), 不是 MEDIUM(fail-open)。
    攻击者可能构造不在 map 中的操作名来绕过 stake gate。
    """
    from hippo.embedding.memory_safety import _OPERATION_STAKE_MAP as _MS_MAP

    op_lower = operation.lower().strip()
    if op_lower in _EXTRA_HIGH_RISK:
        return _EXTRA_HIGH_RISK[op_lower]
    if op_lower in _MS_MAP:
        return _MS_MAP[op_lower]
    return StakeLevel.HIGH


# HIGH/CRITICAL 操作需要人类确认
_APPROVED_OPS_FILE = Path(
    os.environ.get(
        "HIPPO_GOVERNANCE_APPROVED",
        Path.home() / ".openclaw" / "workspace" / "memory" / "audit_log" / "approved_ops.json",
    )
)

# Module-level cache keyed by (st_ino, st_mtime_ns, st_size) (initialized to avoid cold-start NameError).
_approved_cache: Optional[set] = None
_approved_stat_key: Optional[Tuple[int, int, int]] = None


@dataclass
class Decision:
    """stake gate 对单次工具调用的裁决."""

    allowed: bool
    stake: StakeLevel
    reason: str = ""
    needs_human: bool = False


def _is_hex64(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _load_approved() -> set:
    """加载已批准的操作白名单(带 inode/mtime_ns/size 缓存)."""
    global _approved_cache, _approved_stat_key
    try:
        st = _APPROVED_OPS_FILE.stat()
    except FileNotFoundError:
        _approved_cache = None
        _approved_stat_key = None
        return set()
    except OSError:
        return set()
    stat_key = (st.st_ino, st.st_mtime_ns, st.st_size)
    if _approved_cache is not None and stat_key == _approved_stat_key:
        return set(_approved_cache)
    try:
        data = json.loads(_APPROVED_OPS_FILE.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return set()
        raw_approved = data.get("approved", [])
        if not isinstance(raw_approved, list):
            return set()
        _approved_cache = {item for item in raw_approved if isinstance(item, str)}
        _approved_stat_key = stat_key
        return set(_approved_cache)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError, TypeError, ValueError):
        return set()


# ---- R2: audit log ----

_AUDIT_DIR = Path(
    os.environ.get(
        "HIPPO_GOVERNANCE_AUDIT_DIR",
        Path.home() / ".openclaw" / "workspace" / "memory" / "audit_log",
    )
)


def _canonical_json(payload: Dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False)


def _compute_entry_hash(entry: Dict[str, Any]) -> str:
    body = {k: v for k, v in entry.items() if k != "this_hash"}
    return hashlib.sha256(_canonical_json(body).encode("utf-8")).hexdigest()


def _sorted_audit_files(audit_dir: Path) -> list[Path]:
    if not audit_dir.exists():
        return []
    return sorted(p for p in audit_dir.glob("*.jsonl") if p.is_file() and not p.is_symlink())


def _last_hash_in_dir(audit_dir: Path) -> str:
    """Return the latest valid 64-char lowercase SHA-256 hash across sorted daily audit files."""
    files = _sorted_audit_files(audit_dir)
    for path in reversed(files):
        try:
            lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                continue
            last = json.loads(lines[-1])
            h = last.get("this_hash") if isinstance(last, dict) else None
            if _is_hex64(h):
                return h
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            continue
    return GENESIS_HASH


def verify_chain(audit_dir: Optional[Path] = None) -> Tuple[bool, Optional[str]]:
    """
    校验跨天连续的 SHA-256 哈希链.

    Returns:
        (True, None) 校验通过；(False, reason) 发现断链/篡改/损坏 JSON/读取错误。
    """
    target_dir = Path(audit_dir) if audit_dir is not None else _AUDIT_DIR
    files = _sorted_audit_files(target_dir)
    if not files:
        return True, None

    expected_prev = GENESIS_HASH
    for path in files:
        try:
            raw_lines = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError) as exc:
            return False, f"{path.name}: failed to read ({exc})"
        for line_no, raw in enumerate(raw_lines, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as exc:
                return False, f"{path.name}:{line_no}: invalid JSON ({exc})"
            if not isinstance(entry, dict):
                return False, f"{path.name}:{line_no}: entry must be a JSON object"
            prev_hash = entry.get("prev_hash")
            this_hash = entry.get("this_hash")
            if not _is_hex64(prev_hash):
                return False, f"{path.name}:{line_no}: missing or non-64-hex prev_hash"
            if prev_hash != expected_prev:
                return False, f"{path.name}:{line_no}: prev_hash mismatch (chain broken)"
            if not _is_hex64(this_hash):
                return False, f"{path.name}:{line_no}: missing or non-64-hex this_hash"
            recomputed = _compute_entry_hash(entry)
            if this_hash != recomputed:
                return False, f"{path.name}:{line_no}: this_hash mismatch (content tampered)"
            expected_prev = this_hash
    return True, None


# ---- R3: loop guard ----

_LOOP_WINDOW = 5  # 检测窗口:最近 N 次调用
_LOOP_THRESHOLD = 3  # 窗口内相同调用超过此次 = 死循环


def _call_signature(tool_name: str, args: Dict) -> str:
    """生成工具调用的唯一签名(用于去重检测)."""
    raw = json.dumps({"tool": tool_name, "args": args}, sort_keys=True, ensure_ascii=False)
    return hashlib.md5(raw.encode()).hexdigest()[:16]


# ---- 组合 ----


@dataclass
class Governance:
    """
    治理三件套组合. 零依赖, 即插即用.

    初始化:
        gov = Governance()
        # 或自定义: Governance(audit_dir=..., auto_approve_low=True)

    在 loop 里:
        decision = gov.check(tool_name, args)
        if not decision.allowed:
            print(f"❌ {decision.reason}")
            continue
        result = execute_tool(...)
        gov.log(tool_name, args, result)
    """

    audit_dir: Optional[Path] = None
    auto_approve_low: bool = True  # LOW stake 自动放行
    max_result_len: int = 500  # 审计日志 result 截断长度
    _call_history: deque = field(default_factory=lambda: deque(maxlen=_LOOP_WINDOW))

    def __post_init__(self):
        if self.audit_dir is None:
            self.audit_dir = _AUDIT_DIR
        self.audit_dir = Path(self.audit_dir)
        self.audit_dir.mkdir(parents=True, exist_ok=True)

    def check(self, tool_name: str, args: Optional[Dict] = None) -> Decision:
        """
        R1+R3: 检查工具调用是否允许执行.

        先查 loop guard(死循环?) → 再查 stake gate(需要确认?)
        """
        args = args or {}

        # R3: loop guard - 窗口内相同签名超过阈值 = 死循环
        sig = _call_signature(tool_name, args)
        self._call_history.append(sig)
        recent_same = sum(1 for s in self._call_history if s == sig)
        if recent_same >= _LOOP_THRESHOLD:
            return Decision(
                allowed=False,
                stake=get_stake(tool_name),
                reason=f"Loop detected: '{tool_name}' called {recent_same}x in last {len(self._call_history)} calls",
            )

        # R1: stake gate
        stake = get_stake(tool_name)

        if stake == StakeLevel.LOW and self.auto_approve_low:
            return Decision(allowed=True, stake=stake)

        if stake in (StakeLevel.HIGH, StakeLevel.CRITICAL):
            approved = _load_approved()
            sig_full = f"{tool_name}:{sig}"
            if sig_full in approved:
                return Decision(allowed=True, stake=stake)
            return Decision(
                allowed=False,
                stake=stake,
                needs_human=True,
                reason=(
                    f"Operation '{tool_name}' is {stake.value} stake and requires human approval. "
                    f"To auto-approve, add '{sig_full}' to {_APPROVED_OPS_FILE}"
                ),
            )

        # MEDIUM: 放行但记录
        return Decision(allowed=True, stake=stake)

    def log(self, tool_name: str, args: Dict, result: Any, note: str = "") -> bool:
        """
        R2: 追加审计日志. append-only, 按天分文件, 跨天续链完整 64 位 SHA-256.

        说明: 该哈希链提供 tamper-evident 校验（可用 ``verify_chain()`` 验证），
        不能防御同 UID 进程重写整个目录并重算哈希。
        """
        path = self.audit_dir / f"{datetime.now(timezone.utc).strftime('%Y-%m-%d')}.jsonl"
        prev_hash = _last_hash_in_dir(self.audit_dir)

        entry: Dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "tool": tool_name,
            "args": _safe_serialize(args),
            "result": _safe_serialize(result, limit=self.max_result_len),
            "stake": get_stake(tool_name).value,
            "prev_hash": prev_hash,
        }
        if note:
            entry["note"] = note

        entry["this_hash"] = _compute_entry_hash(entry)

        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return True

    def verify_chain(self) -> Tuple[bool, Optional[str]]:
        """校验当前 ``self.audit_dir`` 下的完整跨天审计哈希链."""
        return verify_chain(self.audit_dir)

    def approve(self, tool_name: str, args: Dict, note: str = "") -> bool:
        """
        将某操作加入白名单(永久批准).

        同时写入审计日志, 记录谁批准了什么。
        """
        approved = set(_load_approved())
        sig = _call_signature(tool_name, args)
        key = f"{tool_name}:{sig}"
        approved.add(key)
        _APPROVED_OPS_FILE.parent.mkdir(parents=True, exist_ok=True)
        _APPROVED_OPS_FILE.write_text(
            json.dumps({"approved": sorted(approved)}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self.log(tool_name, args, {"approved": key}, note=f"APPROVED {note}".strip())
        global _approved_cache, _approved_stat_key
        _approved_cache = None
        _approved_stat_key = None
        return True

    def coverage_report(self) -> Dict:
        """P1-1: 覆盖声明."""
        from hippo.embedding.memory_safety import _OPERATION_STAKE_MAP as _MS_MAP

        combined = {}
        for op, stake in _MS_MAP.items():
            combined[op] = stake.value
        for op, stake in _EXTRA_HIGH_RISK.items():
            combined[op] = stake.value
        return {
            "covered_operations": combined,
            "covered_count": len(combined),
            "unknown_operation_policy": "fail-safe HIGH (requires human approval)",
            "disclaimer": (
                "Coverage is limited to known operation names. "
                "Unknown operations default to HIGH stake. "
                "Production leak rate is NOT quantified."
            ),
        }

    def set_trust_anchor(self, anchor: str) -> None:
        """P1-2: 显式信任根声明."""
        if not anchor or not anchor.strip():
            raise ValueError("Trust anchor must be a non-empty string")
        self._trust_anchor = anchor.strip()
        self.log(
            "_internal_meta",
            {"action": "set_trust_anchor"},
            {"anchor": anchor.strip()},
            note=f"Trust anchor declared: {anchor.strip()}",
        )

    def get_trust_anchor(self) -> Optional[str]:
        """返回当前声明的信任根."""
        return getattr(self, "_trust_anchor", None)


def _safe_serialize(obj: Any, limit: int = 500) -> str:
    """安全序列化任意对象为字符串(截断超长值)."""
    try:
        s = json.dumps(obj, ensure_ascii=False, default=str)
        return s[:limit] if len(s) > limit else s
    except (TypeError, ValueError):
        return str(obj)[:limit]


__all__ = ["GENESIS_HASH", "Governance", "Decision", "StakeLevel", "get_stake", "verify_chain"]
