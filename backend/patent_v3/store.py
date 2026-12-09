"""Transactional, owner-scoped storage for the AgroNexus patent workflow."""
from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
from uuid import uuid4

_SCHEMA = Path(__file__).with_name("schema.sql")
Event = dict
Profile = dict


class Store:
    """Use one transaction per workflow transition.

    A write transaction pins the current profile and event watermark and commits
    the complete transition atomically. A read transaction is query-only and
    uses one SQLite snapshot. The caller supplies an already-authorized scope.
    """

    def __init__(self, path: str | Path):
        self.path = str(path)
        self._memory = self.path == ":memory:"
        self._dsn = (
            f"file:agronexus-patent-{uuid4().hex}?mode=memory&cache=shared"
            if self._memory else self.path
        )
        self._keeper: sqlite3.Connection | None = None
        self._closed = False
        conn = self._connect()
        try:
            conn.executescript(_SCHEMA.read_text(encoding="utf-8"))
        except BaseException:
            conn.close()
            raise
        if self._memory:
            self._keeper = conn
        else:
            conn.close()

    def _connect(self) -> sqlite3.Connection:
        if self._closed:
            raise RuntimeError("store is closed")
        conn = sqlite3.connect(
            self._dsn, uri=self._memory, timeout=5, isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA recursive_triggers = ON")
        conn.execute("PRAGMA busy_timeout = 5000")
        return conn

    @contextmanager
    def write(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    @contextmanager
    def read(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            conn.execute("PRAGMA query_only = ON")
            conn.execute("BEGIN")
            yield conn
        finally:
            conn.rollback()
            conn.close()

    def close(self) -> None:
        self._closed = True
        if self._keeper is not None:
            self._keeper.close()
            self._keeper = None

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _identifier(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{name} must be a nonblank, trimmed string")
    return value


def _json(payload: dict) -> str:
    if not isinstance(payload, dict):
        raise ValueError("payload must be a JSON object")
    def check_keys(value: object) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                if not isinstance(key, str):
                    raise ValueError("payload keys must be strings")
                check_keys(child)
        elif isinstance(value, (tuple, list)):
            for child in value:
                check_keys(child)
    try:
        check_keys(payload)
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError("payload must be finite JSON with string keys") from exc


def _require_tx(conn: sqlite3.Connection) -> None:
    if not conn.in_transaction or conn.execute("PRAGMA query_only").fetchone()[0]:
        raise RuntimeError("a Store.write() transaction is required")


def _event(row: sqlite3.Row) -> Event:
    return {
        "seq": row["seq"], "id": row["id"], "kind": row["kind"],
        "payload": json.loads(row["payload_json"]),
    }


def get(conn: sqlite3.Connection, scope: str, kind: str, ident: str) -> Event | None:
    row = conn.execute(
        "SELECT seq,kind,id,payload_json FROM patent_events WHERE scope=? AND kind=? AND id=?",
        (_identifier(scope, "scope"), _identifier(kind, "kind"), _identifier(ident, "id")),
    ).fetchone()
    return _event(row) if row is not None else None


def put(
    conn: sqlite3.Connection,
    scope: str,
    kind: str,
    ident: str,
    payload: dict,
    *,
    links: Iterable[tuple[str, str]] = (),
) -> Event:
    """Append one immutable event. Exact canonical content and links replay."""
    _require_tx(conn)
    scope, kind, ident = (
        _identifier(scope, "scope"), _identifier(kind, "kind"), _identifier(ident, "id"),
    )
    encoded = _json(payload)
    references = sorted({
        (_identifier(parent_kind, "parent kind"), _identifier(parent_id, "parent id"))
        for parent_kind, parent_id in links
    })
    if (kind, ident) in references:
        raise ValueError("an event cannot link to itself")
    saved = conn.execute(
        "SELECT seq,kind,id,payload_json FROM patent_events WHERE scope=? AND kind=? AND id=?",
        (scope, kind, ident),
    ).fetchone()
    if saved is not None:
        stored_links = [
            tuple(row) for row in conn.execute(
                """SELECT parent_kind,parent_id FROM patent_event_links
                   WHERE scope=? AND kind=? AND id=? ORDER BY parent_kind,parent_id""",
                (scope, kind, ident),
            )
        ]
        if saved["payload_json"] != encoded or stored_links != references:
            raise ValueError("event id conflicts with a previous write")
        return _event(saved)
    for parent_kind, parent_id in references:
        if get(conn, scope, parent_kind, parent_id) is None:
            raise ValueError("linked event does not exist in this scope")
    cursor = conn.execute(
        "INSERT INTO patent_events(scope,kind,id,payload_json) VALUES(?,?,?,?)",
        (scope, kind, ident, encoded),
    )
    conn.executemany(
        "INSERT INTO patent_event_links(scope,kind,id,parent_kind,parent_id) VALUES(?,?,?,?,?)",
        ((scope, kind, ident, parent_kind, parent_id) for parent_kind, parent_id in references),
    )
    return {"seq": cursor.lastrowid, "id": ident, "kind": kind, "payload": json.loads(encoded)}


def records(
    conn: sqlite3.Connection, scope: str, kind: str, cutoff: int | None = None,
) -> list[Event]:
    params = (_identifier(scope, "scope"), _identifier(kind, "kind"))
    where = "scope=? AND kind=?"
    if cutoff is not None:
        if type(cutoff) is not int or cutoff < 0:
            raise ValueError("cutoff must be a nonnegative integer")
        where += " AND seq<=?"
        params += (cutoff,)
    return [
        _event(row) for row in conn.execute(
            f"SELECT seq,kind,id,payload_json FROM patent_events WHERE {where} ORDER BY seq",
            params,
        )
    ]


def watermark(conn: sqlite3.Connection, scope: str) -> int:
    return conn.execute(
        "SELECT coalesce(max(seq),0) FROM patent_events WHERE scope=?",
        (_identifier(scope, "scope"),),
    ).fetchone()[0]


def active(conn: sqlite3.Connection, scope: str, profile: str) -> Profile | None:
    row = conn.execute(
        """SELECT v.version,v.payload_json FROM patent_active_profiles AS a
           JOIN patent_profile_versions AS v USING(scope,profile,version)
           WHERE a.scope=? AND a.profile=?""",
        (_identifier(scope, "scope"), _identifier(profile, "profile")),
    ).fetchone()
    return {"version": row["version"], "payload": json.loads(row["payload_json"])} if row else None


def versions(conn: sqlite3.Connection, scope: str, profile: str) -> list[Profile]:
    """Return immutable versions, including each version's parent."""
    return [
        {
            "version": row["version"], "parent_version": row["parent_version"],
            "payload": json.loads(row["payload_json"]),
        }
        for row in conn.execute(
            """SELECT version,parent_version,payload_json FROM patent_profile_versions
               WHERE scope=? AND profile=? ORDER BY version""",
            (_identifier(scope, "scope"), _identifier(profile, "profile")),
        )
    ]


def activate(
    conn: sqlite3.Connection, scope: str, profile: str,
    parent_version: int | None, payload: dict,
) -> Profile:
    """Initialize version one or atomically advance the exact active parent."""
    _require_tx(conn)
    scope, profile = _identifier(scope, "scope"), _identifier(profile, "profile")
    if parent_version is not None and (type(parent_version) is not int or parent_version < 1):
        raise ValueError("parent version must be a positive integer or None")
    encoded = _json(payload)
    previous = active(conn, scope, profile)
    if (previous["version"] if previous else None) != parent_version:
        raise ValueError("stale profile parent")
    version = 1 if parent_version is None else parent_version + 1
    conn.execute(
        """INSERT INTO patent_profile_versions(scope,profile,version,parent_version,payload_json)
           VALUES(?,?,?,?,?)""",
        (scope, profile, version, parent_version, encoded),
    )
    if parent_version is None:
        conn.execute(
            "INSERT INTO patent_active_profiles(scope,profile,version) VALUES(?,?,?)",
            (scope, profile, version),
        )
    else:
        cursor = conn.execute(
            "UPDATE patent_active_profiles SET version=? WHERE scope=? AND profile=? AND version=?",
            (version, scope, profile, parent_version),
        )
        if cursor.rowcount != 1:  # Defensive; BEGIN IMMEDIATE serializes concurrent writers.
            raise RuntimeError("profile pointer changed during transaction")
    return {"version": version, "payload": json.loads(encoded)}
