"""Tests for SQLite session persistence: encryption, retention, and cross-process locking."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from backend.core.config import Settings
from backend.core.engine import AshcombeChatbot
from backend.core.knowledge_base import AgencyKnowledgeBase
from backend.core.storage import (
    create_session_file_lock,
    create_sqlite_checkpointer,
    purge_expired_sessions,
)
from tests.test_validators_and_tools import DeterministicHashEmbeddings

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
KEY = "ab" * 32


def _bot(saver, session_lock=None) -> AshcombeChatbot:
    return AshcombeChatbot(
        settings=Settings(data_dir=DATA_DIR, llm_api_key="", embedding_provider="local"),
        kb=AgencyKnowledgeBase.from_data_dir(DATA_DIR, DeterministicHashEmbeddings()),
        use_llm=False,
        checkpointer=saver,
        session_lock=session_lock,
    )


def _stored_bytes(folder: Path) -> bytes:
    return b"".join(p.read_bytes() for p in folder.iterdir() if p.is_file())


@pytest.mark.parametrize("key, readable", [("", True), (KEY, False)])
def test_encryption_key_hides_visitor_details_on_disk(tmp_path: Path, key: str, readable: bool) -> None:
    saver = create_sqlite_checkpointer(tmp_path / "chat.db", key)
    bot = _bot(saver)
    bot.start_session("s1")
    bot.chat("s1", "Oliverxyz")

    assert (b"Oliverxyz" in _stored_bytes(tmp_path)) is readable
    assert (tmp_path / "chat.db").stat().st_mode & 0o077 == 0
    saver.conn.close()

    reopened = create_sqlite_checkpointer(tmp_path / "chat.db", key)
    assert _bot(reopened).get_state("s1").visitor_name == "Oliverxyz"
    reopened.conn.close()


def test_malformed_encryption_key_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="DATABASE_ENCRYPTION_KEY"):
        create_sqlite_checkpointer(tmp_path / "chat.db", "too-short")


def test_purge_deletes_only_idle_sessions(tmp_path: Path) -> None:
    saver = create_sqlite_checkpointer(tmp_path / "chat.db")
    bot = _bot(saver)
    bot.start_session("s1")
    now = datetime.now(timezone.utc)

    assert purge_expired_sessions(saver, 30, now=now + timedelta(days=29)) == 0
    assert purge_expired_sessions(saver, 0, now=now + timedelta(days=999)) == 0
    assert bot.has_session("s1")
    assert purge_expired_sessions(saver, 30, now=now + timedelta(days=31)) == 1
    assert not bot.has_session("s1")
    saver.conn.close()


def test_two_engines_sharing_a_database_do_not_lose_turns(tmp_path: Path) -> None:
    """Two engines with separate connections stand in for two API workers."""
    path = tmp_path / "chat.db"
    lock = create_session_file_lock(path)
    if lock is None:
        pytest.skip("cross-process locking needs fcntl")
    savers = [create_sqlite_checkpointer(path) for _ in range(2)]
    bots = [_bot(saver, create_session_file_lock(path)) for saver in savers]
    bots[0].start_session("s1")

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda i: bots[i % 2].chat("s1", "What are your opening hours?"), range(20)))

    assert [t.turn_index for t in bots[0].get_traces("s1")] == list(range(1, 21))
    assert len(bots[1].get_history("s1")[0]) == 41
    for saver in savers:
        saver.conn.close()
