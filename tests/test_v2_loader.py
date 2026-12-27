"""Offline tests for the pinned V2.1 reader, using only synthetic literals."""

import unittest
from pathlib import Path
from string import ascii_uppercase
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from extensions import icub_v2 as v2


class V2LoaderTests(unittest.TestCase):
    def test_size_and_digest_checked_before_opcode_inspection(self):
        with TemporaryDirectory() as directory, patch.object(v2, "genops") as inspect:
            path = Path(directory) / "samples.pkl"
            path.write_bytes(b"wrong file")
            with self.assertRaisesRegex(ValueError, "size"):
                v2.load_v2(path)
            with patch.object(v2, "ARCHIVE_SIZE", path.stat().st_size):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    v2.load_v2(path)
            inspect.assert_not_called()

    def test_c_reuses_storage_order_literal(self):
        # Protocol 5, string C, MEMOIZE, BINGET 0, STOP.
        stream = b"\x80\x05\x8c\x01C\x94h\x00."
        self.assertEqual(list(v2._tokens(stream)), ["PROTO", "C", "C", "STOP"])

    def test_checks_every_recording_key(self):
        names = ["braille_letters"] * 2700
        letters = ["Space"] * 100 + [c for c in ascii_uppercase for _ in range(100)]
        reps = np.tile(np.arange(100, dtype="<i8"), 27)
        labels, indices = v2._keys(iter(names + letters), reps.tobytes())
        np.testing.assert_array_equal(labels, letters)
        np.testing.assert_array_equal(indices, reps)
        with self.assertRaisesRegex(ValueError, "label order"):
            v2._keys(iter(names + letters[:-1] + ["Y"]), reps.tobytes())
        reps[-1] = 98
        with self.assertRaisesRegex(ValueError, "repetition order"):
            v2._keys(iter(names + letters), reps.tobytes())

    def test_dtype_reference_requires_little_endian_descriptor(self):
        def vector(endian):
            yield from (
                bytearray(16),
                ("ref", 30),
                "f8",
                "NEWFALSE",
                "NEWTRUE",
                "TUPLE3",
            )
            yield from (("REDUCE", 106), 3, endian, "NONE", "NONE", "NONE", -1, -1, 0)
            yield from ("TUPLE", "BUILD", 2, "TUPLE1", "C", "TUPLE", ("REDUCE", 110))

        dtypes = {}
        with self.assertRaises(ValueError):
            v2._vector(vector(">"), dtypes, "f8", (2,))
        self.assertEqual(dtypes, {})
        v2._vector(vector("<"), dtypes, "f8", (2,))
        self.assertEqual(dtypes, {("ref", 106): "f8"})

    def test_matrix_checks_shape_dtype_order_and_bytes(self):
        dtypes = {("ref", 106): "f8", ("ref", 64): "i8"}
        samples = np.arange(350 * 12, dtype="<f8").tobytes()

        def matrix(width=12, dtype=106, order="NEWFALSE", data=samples):
            yield from v2._ARRAY_PREFIX
            yield from (("REDUCE", 999), 1, 350, width, "TUPLE2")
            yield from (("ref", dtype), order, data, "TUPLE", "BUILD")

        self.assertEqual(v2._matrix(matrix(), dtypes, 12), samples)
        robot = {"width": 9, "data": bytes(25200)}
        self.assertEqual(v2._matrix(matrix(**robot), dtypes, 9), robot["data"])
        for bad in (robot, {"dtype": 64}, {"order": "NEWTRUE"}, {"data": bytes(25200)}):
            with self.subTest(field=next(iter(bad))), self.assertRaises(ValueError):
                v2._matrix(matrix(**bad), dtypes, 12)
