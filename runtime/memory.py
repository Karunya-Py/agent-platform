"""
File-backed agent memory.

Each memory is one JSON file in the store directory:

    {
        "id": "<uuid>",
        "entries": [
            {"content": "...", "type": "...", "timestamp": "2026-11-29T11:30:00Z"}
        ]
    }

Usage:
    mem = Memory.create()
    mem.add("User prefers dark mode", type="preference")
    mem = Memory.load(mem.id)
    mem.recent(5)
    mem.search("dark", type="preference")
"""

from __future__ import annotations

import copy
import json
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from filelock import FileLock  # pip install filelock

DEFAULT_STORE = Path(__file__).resolve().parent / "memory" / "store"

Entry = dict[str, Any]


def _resolve_store(store: str | Path | None = None) -> Path:
    """Explicit arg > MEMORY_STORE_PATH env var > folder next to this file."""
    path = Path(store or os.getenv("MEMORY_STORE_PATH") or DEFAULT_STORE)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _normalize_id(memory_id: str) -> str:
    """Accept only real UUIDs, which also blocks path traversal."""
    try:
        return str(uuid.UUID(str(memory_id)))
    except ValueError:
        raise ValueError(f"Invalid memory ID: {memory_id!r}") from None


class MemoryError(Exception):
    """Raised when a memory file is missing or malformed."""


class Memory:
    """One agent memory, persisted as a single JSON file.

    Every write happens under a file lock and re-reads the file first,
    so several processes can add to the same memory without losing entries.
    """

    def __init__(self, memory_id: str, store: Path) -> None:
        # Use Memory.create() or Memory.load() rather than calling this directly.
        self.id = memory_id
        self.store = store
        self.file_path = store / f"{memory_id}.json"
        self._lock = FileLock(str(self.file_path) + ".lock", timeout=10)
        self._entries: list[Entry] = []

    # ---------- construction ----------

    @classmethod
    def create(cls, store: str | Path | None = None) -> "Memory":
        mem = cls(str(uuid.uuid4()), _resolve_store(store))
        with mem._lock:
            mem._write([])
        return mem

    @classmethod
    def load(cls, memory_id: str, store: str | Path | None = None) -> "Memory":
        mem = cls(_normalize_id(memory_id), _resolve_store(store))
        with mem._lock:
            mem._entries = mem._read()
        return mem

    @classmethod
    def exists(cls, memory_id: str, store: str | Path | None = None) -> bool:
        return (_resolve_store(store) / f"{_normalize_id(memory_id)}.json").exists()

    @classmethod
    def list_ids(cls, store: str | Path | None = None) -> list[str]:
        return sorted(p.stem for p in _resolve_store(store).glob("*.json"))

    # ---------- writing ----------

    def add(self, content: Any, type: str) -> int:
        """Append an entry and return its index.

        `content` can be anything JSON-serializable (usually a string).
        Nothing is changed if serialization fails.
        """
        if not isinstance(type, str) or not type.strip():
            raise ValueError("Entry type must be a non-empty string")

        entry: Entry = {"content": content, "type": type.strip(), "timestamp": _utc_now()}
        json.dumps(entry, ensure_ascii=False)  # fail before touching any state

        with self._lock:
            entries = self._read()  # pick up entries written by other processes
            entries.append(entry)
            self._write(entries)
            self._entries = entries
        return len(entries) - 1

    def refresh(self) -> None:
        """Reload from disk (to see entries added by another process)."""
        with self._lock:
            self._entries = self._read()

    # ---------- reading ----------

    def get(self, index: int) -> Entry | None:
        if 0 <= index < len(self._entries):
            return copy.deepcopy(self._entries[index])
        return None

    def all(self, type: str | None = None) -> list[Entry]:
        return copy.deepcopy(
            [e for e in self._entries if type is None or e["type"] == type]
        )

    def recent(self, n: int = 10, type: str | None = None) -> list[Entry]:
        """The last n entries, oldest first (the order to put in a prompt)."""
        return self.all(type)[-n:] if n > 0 else []

    def search(self, query: str, type: str | None = None, limit: int = 10) -> list[Entry]:
        """Case-insensitive substring search, newest matches first."""
        q = query.lower()
        hits = [
            e for e in reversed(self._entries)
            if (type is None or e["type"] == type) and q in _as_text(e["content"]).lower()
        ]
        return copy.deepcopy(hits[:limit])

    def types(self) -> set[str]:
        return {e["type"] for e in self._entries}

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self) -> Iterator[Entry]:
        return iter(self.all())

    def __repr__(self) -> str:
        return f"Memory(id={self.id!r}, entries={len(self)})"

    # ---------- disk I/O (call with the lock held) ----------

    def _read(self) -> list[Entry]:
        if not self.file_path.exists():
            raise MemoryError(f"No memory found with ID: {self.id}")
        try:
            data = json.loads(self.file_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise MemoryError(f"Corrupt memory file {self.file_path}: {e}") from e

        if not isinstance(data, dict) or data.get("id") != self.id:
            raise MemoryError(f"Memory ID mismatch in {self.file_path}")
        entries = data.get("entries", [])
        if not isinstance(entries, list) or not all(_valid_entry(e) for e in entries):
            raise MemoryError(f"Malformed entries in {self.file_path}")
        return entries

    def _write(self, entries: list[Entry]) -> None:
        data = {"id": self.id, "entries": entries}
        # Unique temp file in the same folder, then an atomic swap.
        fd, tmp = tempfile.mkstemp(dir=self.store, prefix=f".{self.id}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.file_path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise


def _valid_entry(e: Any) -> bool:
    return (
        isinstance(e, dict)
        and {"content", "type", "timestamp"} <= e.keys()
        and isinstance(e["type"], str)
        and isinstance(e["timestamp"], str)
    )


def _as_text(content: Any) -> str:
    return content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)