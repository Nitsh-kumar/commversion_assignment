# 0004: SQLite Session Persistence for the API

Status: accepted

## Context

Sessions lived in LangGraph's in-process `MemorySaver`, so a backend restart lost every conversation, workers could not share sessions, and refreshing the page cleared the chat history.

## Decision

The API injects LangGraph's `SqliteSaver` through the engine's existing `checkpointer` parameter. `backend/core/storage.py` owns the file, optional AES-256 encryption (`DATABASE_ENCRYPTION_KEY`), deletion of idle sessions (`SESSION_RETENTION_DAYS`), and a `flock`-based session lock shared by all workers. The CLI, eval, and tests keep `MemorySaver`.

The browser remembers its own session ids in a cookie and reloads them through `GET /sessions/{id}`.

## Considered Options

- **Postgres or Redis**: Rejected for now because it adds a service to run; needed once the API runs on more than one machine.
- **An endpoint listing all sessions**: Rejected because, without login, it would expose every visitor's chats.
- **Session ids in the page URL**: Rejected because sharing or logging the link would share the chat.

## Consequences

- Losing or changing the encryption key makes saved sessions unreadable. Session ids, timestamps, and step metadata are not encrypted.
- Anyone using the same browser can reopen its chats until the cookie expires (30 days).
- File locks work on one machine only; on Windows the engine falls back to in-process locks, so run one worker there.
