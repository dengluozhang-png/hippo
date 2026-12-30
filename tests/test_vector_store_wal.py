"""Tests verifying SQLite WAL mode and busy_timeout hardening on VectorStore."""

from __future__ import annotations

import threading
from pathlib import Path

from hippo.embedding import VectorStore


def test_file_store_enables_wal_and_busy_timeout(tmp_path: Path):
    import os
    import stat

    db = tmp_path / "vec.db"
    store = VectorStore(str(db), mode="sparse")
    try:
        assert store._conn is not None
        journal = store._conn.execute("PRAGMA journal_mode").fetchone()[0].lower()
        timeout_ms = store._conn.execute("PRAGMA busy_timeout").fetchone()[0]
        assert journal == "wal"
        assert timeout_ms == 5000
        store.add("perm check")
        if os.name == "posix":
            for path in (db, Path(f"{db}-wal"), Path(f"{db}-shm")):
                if path.exists():
                    mode = stat.S_IMODE(path.stat().st_mode)
                    assert mode == 0o600, f"{path} has mode {oct(mode)}"
    finally:
        store.close()


def test_memory_store_sets_busy_timeout_without_error():
    store = VectorStore(":memory:", mode="sparse")
    try:
        assert store._conn is not None
        timeout_ms = store._conn.execute("PRAGMA busy_timeout").fetchone()[0]
        assert timeout_ms == 5000
        store.add("hello world")
        assert len(store.search("hello", top_k=1)) == 1
    finally:
        store.close()


def test_concurrent_readers_and_writers_with_wal(tmp_path: Path):
    db = tmp_path / "concurrent.db"
    writer_store = VectorStore(str(db), mode="sparse")
    reader_store = VectorStore(str(db), mode="sparse")
    errors: list[BaseException] = []

    def _write() -> None:
        try:
            for i in range(25):
                writer_store.add(f"governance precedent entry {i}")
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def _read() -> None:
        try:
            for _ in range(25):
                assert reader_store._conn is not None
                reader_store._conn.execute("SELECT COUNT(*) FROM documents").fetchone()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    try:
        tw = threading.Thread(target=_write)
        tr = threading.Thread(target=_read)
        tw.start()
        tr.start()
        tw.join()
        tr.join()
        assert not errors
        count = reader_store._conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        assert count == 25
    finally:
        writer_store.close()
        reader_store.close()
