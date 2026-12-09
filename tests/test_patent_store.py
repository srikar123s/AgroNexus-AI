"""Run with python -m unittest discover -s tests -p test_patent_store.py."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest

from backend.patent_v3.store import Store, activate, active, get, put, records, versions, watermark


class PatentStoreTest(unittest.TestCase):
    def setUp(self):
        self.store = Store(":memory:")
        self.addCleanup(self.store.close)

    def test_window_scope_and_exact_retry(self):
        with self.store.write() as conn:
            decision = put(conn, "owner-a", "decision", "d", {"t": 8, "x": [1]})
            first = put(conn, "owner-a", "outcome", "o", {"value": 60}, links=[("decision", "d")])
            cutoff = watermark(conn, "owner-a")
            retry = put(conn, "owner-a", "outcome", "o", {"value": 60}, links=[("decision", "d")])
            self.assertEqual(retry, first)
            self.assertEqual(put(conn, "owner-a", "decision", "d", {"x": [1], "t": 8}), decision)
            for payload, links in [({"value": 61}, [("decision", "d")]), ({"value": 60}, [])]:
                with self.assertRaisesRegex(ValueError, "conflicts"):
                    put(conn, "owner-a", "outcome", "o", payload, links=links)
            with self.assertRaisesRegex(ValueError, "scope"):
                put(conn, "owner-b", "outcome", "not-visible", {}, links=[("decision", "d")])
            next_revision = put(conn, "owner-a", "outcome", "o2", {}, links=[("outcome", "o")])
            other = put(conn, "owner-b", "outcome", "o", {"value": 20})
        with self.store.read() as conn:
            self.assertEqual(records(conn, "owner-a", "outcome", cutoff), [first])
            self.assertEqual(records(conn, "owner-a", "outcome", 0), [])
            self.assertEqual(records(conn, "owner-a", "outcome"), [first, next_revision])
            self.assertEqual(records(conn, "owner-b", "outcome"), [other])
            self.assertEqual(watermark(conn, "owner-a"), next_revision["seq"])
            self.assertIsNone(get(conn, "owner-b", "decision", "d"))

    def test_foreign_keys_and_immutability(self):
        with self.store.write() as conn:
            put(conn, "owner", "decision", "d", {})
            with self.assertRaisesRegex(sqlite3.IntegrityError, "FOREIGN KEY"):
                conn.execute(
                    "INSERT INTO patent_event_links VALUES(?,?,?,?,?)",
                    ("owner", "decision", "d", "execution", "nonexistent"),
                )
            with self.assertRaisesRegex(sqlite3.IntegrityError, "immutable event"):
                conn.execute("UPDATE patent_events SET payload_json = '{}'")
            with self.assertRaisesRegex(sqlite3.IntegrityError, "immutable event"):
                conn.execute("DELETE FROM patent_events")
            with self.assertRaisesRegex(sqlite3.IntegrityError, "immutable event"):
                conn.execute("INSERT OR REPLACE INTO patent_events(scope,kind,id,payload_json) VALUES('owner','decision','d','{}')")
            put(conn, "owner", "execution", "e", {}, links=[("decision", "d")])
            with self.assertRaisesRegex(sqlite3.IntegrityError, "parent must precede"):
                conn.execute("INSERT INTO patent_event_links VALUES('owner','decision','d','execution','e')")

    def test_rollback_and_compare_and_swap(self):
        with self.store.write() as conn:
            self.assertIsNone(active(conn, "owner", "tomato"))
            initial = activate(conn, "owner", "tomato", None, {"weights": [0.5, 0.5]})
        try:
            with self.store.write() as conn:
                put(conn, "owner", "proposal", "will-rollback", {})
                activate(conn, "owner", "tomato", 1, {"weights": [0.6, 0.4]})
                raise RuntimeError("force rollback")
        except RuntimeError as exc:
            self.assertEqual(str(exc), "force rollback")
        with self.store.read() as conn:
            self.assertEqual(active(conn, "owner", "tomato"), initial)
            self.assertIsNone(get(conn, "owner", "proposal", "will-rollback"))
            self.assertEqual(len(versions(conn, "owner", "tomato")), 1)
        with self.store.write() as conn:
            updated = activate(conn, "owner", "tomato", 1, {"weights": [0.55, 0.45]})
            with self.assertRaisesRegex(ValueError, "stale"):
                activate(conn, "owner", "tomato", 1, {"weights": [0.6, 0.4]})
        with self.store.read() as conn:
            self.assertEqual(active(conn, "owner", "tomato"), updated)
            self.assertEqual([v["parent_version"] for v in versions(conn, "owner", "tomato")], [None, 1])

    def test_invalid_inputs_and_read_transaction(self):
        with self.store.write() as conn:
            for payload in ({"x": float("nan")}, {"x": {1: "invalid key"}}, []):
                with self.assertRaises(ValueError):
                    put(conn, "owner", "decision", "d", payload)
            with self.assertRaises(ValueError):
                put(conn, " owner ", "decision", "d", {})
        with self.store.read() as conn:
            with self.assertRaises(RuntimeError):
                put(conn, "owner", "decision", "d", {})
            with self.assertRaises(sqlite3.OperationalError):
                conn.execute("DELETE FROM patent_events")
            with self.assertRaises(ValueError):
                records(conn, "owner", "decision", -1)

    def test_disk_persistence_and_concurrent_parent_rejection(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "isolated.sqlite"
            with Store(path) as writer:
                with writer.write() as conn:
                    activate(conn, "owner", "p", None, {"winner": None})
                    put(conn, "owner", "decision", "d", {})
            with Store(path) as store, ThreadPoolExecutor(max_workers=2) as executor:
                start = Barrier(2)
                def try_activate(candidate):
                    start.wait(timeout=5)
                    try:
                        with store.write() as conn:
                            return activate(conn, "owner", "p", 1, {"winner": candidate})
                    except ValueError as exc:
                        self.assertEqual(str(exc), "stale profile parent")
                        return None
                results = list(executor.map(try_activate, ["one", "two"]))
                self.assertEqual(sum(r is not None for r in results), 1)
                with store.read() as conn:
                    self.assertIsNotNone(get(conn, "owner", "decision", "d"))
                    self.assertEqual(active(conn, "owner", "p")["version"], 2)


if __name__ == "__main__":
    unittest.main()
