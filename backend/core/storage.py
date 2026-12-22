"""SQLite persistence for conversation sessions: encryption, retention, and cross-process locking."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
from typing import Callable, ContextManager, Iterator
import uuid
import zlib

from langgraph.checkpoint.serde.encrypted import EncryptedSerializer
from langgraph.checkpoint.sqlite import SqliteSaver

try:
    import fcntl
except ImportError:  # Windows: callers fall back to in-process locks (single worker only)
    fcntl = None

SessionLock = Callable[[str], ContextManager[None]]

_LOCK_STRIPES = 256
_UUID_EPOCH = datetime(1582, 10, 15, tzinfo=timezone.utc)


def create_sqlite_checkpointer(path: Path, encryption_key: str = "") -> SqliteSaver:
    """Open (creating if needed) the SQLite file that stores session state.

    `encryption_key` is 64 hex characters (AES-256). When blank, content is stored unencrypted.
    """
    serde = None
    if encryption_key:
        try:
            key = bytes.fromhex(encryption_key)
        except ValueError:
            key = b""
        if len(key) != 32:
            raise ValueError("DATABASE_ENCRYPTION_KEY must be 64 hexadecimal characters")
        serde = EncryptedSerializer.from_pycryptodome_aes(key=key)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(mode=0o600)
    path.chmod(0o600)
    # FastAPI serves sync endpoints from a thread pool; SqliteSaver serialises access with its own lock.
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.execute("PRAGMA secure_delete=ON")
    saver = SqliteSaver(conn, serde=serde)
    lock = create_session_file_lock(path)
    if lock is None:
        saver.setup()
    else:
        with lock("__setup__"):  # workers may start at the same moment
            saver.setup()
    return saver


def create_session_file_lock(database_path: Path) -> SessionLock | None:
    """Return a per-session lock shared by every process using this database.

    Sessions hash onto a fixed set of lock files so files never accumulate. Returns None
    where `fcntl` is unavailable.
    """
    if fcntl is None:
        return None
    lock_dir = database_path.parent / f"{database_path.name}-locks"
    lock_dir.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def lock(session_id: str) -> Iterator[None]:
        stripe = zlib.crc32(session_id.encode()) % _LOCK_STRIPES
        with open(lock_dir / f"{stripe}.lock", "w") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)  # released when the file closes
            yield

    return lock


def _checkpoint_time(checkpoint_id: str) -> datetime:
    """Read the creation time embedded in a UUIDv6 checkpoint id."""
    digits = uuid.UUID(checkpoint_id).hex
    ticks = int(digits[:12] + digits[13:16], 16)  # 100ns units, skipping the version digit
    return _UUID_EPOCH + timedelta(microseconds=ticks // 10)


def purge_expired_sessions(
    saver: SqliteSaver,
    retention_days: int,
    now: datetime | None = None,
) -> int:
    """Delete sessions with no activity for `retention_days`; 0 keeps them forever."""
    if retention_days <= 0:
        return 0
    cutoff = (now or datetime.now(timezone.utc)) - timedelta(days=retention_days)
    with saver.cursor(transaction=False) as cur:
        latest = cur.execute(
            "SELECT thread_id, MAX(checkpoint_id) FROM checkpoints GROUP BY thread_id"
        ).fetchall()
    expired = [thread_id for thread_id, last in latest if _checkpoint_time(last) < cutoff]
    for thread_id in expired:
        saver.delete_thread(thread_id)
    return len(expired)
