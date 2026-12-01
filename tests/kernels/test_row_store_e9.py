"""CPU checks for the E9 row-store modes."""

import ctypes
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from freetoken.kernel import _row_store


ROW_BYTES = 264
STORE_ROWS = 512


class RowStoreE9Test(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "table"
        self.values = [bytes((row + i * 7) % 251 for i in range(ROW_BYTES)) for row in range(STORE_ROWS)]
        self.path.write_bytes(b"".join(self.values))

    def store(self, *, cache_bytes=0, io_uring=False):
        return _row_store.RowStore(
            [str(self.path)], [0], [0], STORE_ROWS, ROW_BYTES, ROW_BYTES, io_uring, cache_bytes
        )

    def fill(self, store, rows):
        ids = (ctypes.c_int64 * len(rows))(*rows)
        stride = ROW_BYTES + 5
        buf = ctypes.create_string_buffer(len(rows) * stride)
        store.stage_rows(ctypes.addressof(ids), len(rows), ctypes.addressof(buf), stride)
        self.assertEqual(buf.raw, bytes(len(rows) * stride))
        flag = ctypes.c_int64()
        store.flush(ctypes.addressof(flag))
        self.assertEqual(flag.value, 1)
        return buf.raw

    def expected(self, rows):
        return b"".join(self.values[row] + bytes(5) for row in rows)

    def test_exact_hits_collisions_and_cache_disabled(self):
        slot_bytes = ROW_BYTES + 8
        for cache_bytes in (0, 2 * slot_bytes):
            with self.subTest(cache_bytes=cache_bytes):
                store = self.store(cache_bytes=cache_bytes)
                batches = [[0, 1, 0], [1, 1], [2], [0, 0], [0]]
                for rows in batches:
                    self.assertEqual(self.fill(store, rows), self.expected(rows))
                stats = store.io_stats()
                self.assertEqual(stats["logical_rows"], 9)
                self.assertEqual(stats["cache_bytes"], cache_bytes)
                self.assertEqual(stats["completed_reads"], 4 if cache_bytes else 6)
                self.assertEqual(stats["retained_hits"], 2 if cache_bytes else 0)
                self.assertGreaterEqual(stats["read_window_bytes"], stats["completed_reads"] * ROW_BYTES)

    def test_depth_changes_leave_pipelined_order_and_values_intact(self):
        for use_io_uring in (False, True):
            for depth in (1, 32, 128):
                with self.subTest(io_uring=use_io_uring, depth=depth):
                    with patch.dict(os.environ, {"FREETOKEN_ROW_STORE_READER_DEPTH": str(depth)}):
                        store = self.store(io_uring=use_io_uring, cache_bytes=64 * (ROW_BYTES + 8))
                    self.assertEqual(store.io_depth, depth)
                    first = list(range(0, 450, 3))
                    second = list(reversed(first)) + [STORE_ROWS - 1]
                    self.assertEqual(self.fill(store, first), self.expected(first))
                    self.assertEqual(self.fill(store, second), self.expected(second))
                    self.assertEqual(store.io_stats()["logical_rows"], len(first) + len(second))

    def test_failed_read_drains_pending_and_retry_returns_new_rows(self):
        store = self.store(cache_bytes=2 * (ROW_BYTES + 8))
        self.assertEqual(self.fill(store, [0]), self.expected([0]))
        self.path.write_bytes(b"")
        with self.assertRaises(RuntimeError):
            self.fill(store, [0, 1, 400])
        self.path.write_bytes(b"".join(self.values))
        self.assertEqual(self.fill(store, [1, 400]), self.expected([1, 400]))

    def test_depth_rejects_invalid_environment(self):
        for depth in ("abc", "0", "1025"):
            with self.subTest(depth=depth), patch.dict(os.environ, {"FREETOKEN_ROW_STORE_READER_DEPTH": depth}):
                with self.assertRaisesRegex(ValueError, "READER_DEPTH"):
                    self.store()


if __name__ == "__main__":
    unittest.main()
