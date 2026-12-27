"""Read the pinned V2.1 sample file as static literals, without unpickling it."""

from hashlib import file_digest
from itertools import islice
from math import prod
from os import fstat
from pathlib import Path
from pickletools import genops
from string import ascii_uppercase

import numpy as np

NOTICE = (
    "Simon F. Müller-Cleve and Istituto Italiano di Tecnologia (IIT). "
    "Tactile Braille Letters Dataset V2.1. CC BY 4.0. "
    "https://doi.org/10.5281/zenodo.13841759"
)
ARCHIVE_SIZE = 166_782_788
ARCHIVE_SHA256 = "7d87b845eec7fb141453a7500afc686866818f28ce856ee1fde4cd5521661d20"
LETTERS = ("Space", *ascii_uppercase)
REPETITIONS_PER_LABEL = 100
TRIAL_COUNT = len(LETTERS) * REPETITIONS_PER_LABEL
TRIAL_SHAPE = (350, 12)
_COLUMNS = (
    "experiment_name",
    "letter",
    "repetition",
    "perturbation",
    "timestamp",
    "taxel_data",
    "robot_state_data",
)
# The pinned header memoizes _reconstruct, ndarray and its b'b' typecode.
_ARRAY_PREFIX = (("ref", 20), ("ref", 23), 0, "TUPLE1", ("ref", 25), "TUPLE3")
_FROM_BUFFER = ("ref", 60)


def _tokens(source):
    """Expose literal values and structural markers. Never call serialized globals."""
    strings = {}
    memo = 0
    text = None
    for opcode, value, _ in genops(source):
        name = opcode.name
        if name in ("FRAME", "MARK", "APPENDS"):
            continue
        if name == "MEMOIZE":
            if text is not None:
                strings[memo] = text
            memo += 1
        elif name == "SHORT_BINUNICODE":
            yield value
        elif name in ("BINGET", "LONG_BINGET"):
            # The letter C refers back to the earlier array-order literal.
            yield strings.get(value, ("ref", value))
        elif name in ("BININT", "BININT1", "BININT2", "BINBYTES", "BYTEARRAY8"):
            yield value
        elif name == "REDUCE":
            # The following MEMOIZE gives each dtype descriptor its reference.
            yield ("REDUCE", memo)
        else:
            yield name
        text = value if name == "SHORT_BINUNICODE" else None


def _seek(tokens, target):
    """Skip frame metadata, but never skip a data buffer."""
    for token in tokens:
        if token == target:
            return
        if isinstance(token, (bytes, bytearray)):
            break
    raise ValueError(f"Missing V2.1 metadata field {target!r}.")


def _expect(tokens, *expected):
    if tuple(islice(tokens, len(expected))) != expected:
        raise ValueError(f"Unexpected V2.1 schema. Expected {expected!r}.")


def _descriptor_ref(tokens):
    token = next(tokens)
    if not isinstance(token, tuple) or token[0] != "REDUCE":
        raise ValueError("Missing V2.1 descriptor.")
    return ("ref", token[1])


def _buffer(tokens, kind, size):
    value = next(tokens)
    if not isinstance(value, kind) or len(value) != size:
        raise ValueError(f"Expected a V2.1 {kind.__name__} buffer of {size} bytes.")
    return value


def _vector(tokens, dtypes, dtype, shape):
    """Check a NumPy _frombuffer descriptor and record any new dtype definition."""
    data = _buffer(tokens, bytearray, 8 * prod(shape))
    ref = next(tokens)
    if ref == ("ref", 30):  # numpy.dtype in this exact release
        _expect(tokens, dtype, "NEWFALSE", "NEWTRUE", "TUPLE3")
        ref = _descriptor_ref(tokens)
        _expect(tokens, 3, "<", "NONE", "NONE", "NONE", -1, -1, 0, "TUPLE", "BUILD")
        dtypes[ref] = dtype
    elif not isinstance(ref, tuple) or dtypes.get(ref) != dtype:
        raise ValueError("Unexpected V2.1 vector dtype.")
    _expect(tokens, *shape, f"TUPLE{len(shape)}", "C", "TUPLE")
    return data, _descriptor_ref(tokens)


def _matrix(tokens, dtypes, channels):
    """Validate ndarray state version, shape, dtype and Fortran-order flag."""
    _expect(tokens, *_ARRAY_PREFIX)
    _descriptor_ref(tokens)
    _expect(tokens, 1, TRIAL_SHAPE[0], channels, "TUPLE2")
    ref = next(tokens)
    if not isinstance(ref, tuple) or dtypes.get(ref) != "f8":
        raise ValueError("Unexpected V2.1 matrix dtype.")
    _expect(tokens, "NEWFALSE")
    data = _buffer(tokens, bytes, TRIAL_SHAPE[0] * channels * 8)
    _expect(tokens, "TUPLE", "BUILD")
    return data


def _keys(tokens, data):
    repetitions = np.frombuffer(data, dtype="<i8").copy()
    if not np.array_equal(
        repetitions, np.tile(np.arange(REPETITIONS_PER_LABEL), len(LETTERS))
    ):
        raise ValueError("Unexpected V2.1 repetition order.")
    for _ in range(TRIAL_COUNT):
        _expect(tokens, "braille_letters")
    labels = list(islice(tokens, TRIAL_COUNT))
    if labels != [letter for letter in LETTERS for _ in range(REPETITIONS_PER_LABEL)]:
        raise ValueError("Unexpected V2.1 label order.")
    return np.asarray(labels), repetitions


def _extract(tokens):
    # The frame has one int64 block and one 6-by-2700 object block in C order.
    _seek(tokens, _COLUMNS[0])
    _expect(tokens, *_COLUMNS[1:])
    _seek(tokens, "_frombuffer")
    _expect(tokens, "STACK_GLOBAL")
    dtypes = {}
    data, rep_ref = _vector(tokens, dtypes, "i8", (1, TRIAL_COUNT))
    _expect(tokens, *_ARRAY_PREFIX)
    object_ref = _descriptor_ref(tokens)
    _expect(tokens, 1, 6, TRIAL_COUNT, "TUPLE2", ("ref", 33), "NEWFALSE", "EMPTY_LIST")
    labels, repetitions = _keys(tokens, data)

    for width in (2, 350):  # perturbations, timestamps
        for _ in range(TRIAL_COUNT):
            _expect(tokens, _FROM_BUFFER)
            _vector(tokens, dtypes, "f8", (width,))

    X = np.empty((TRIAL_COUNT, *TRIAL_SHAPE), dtype="<f8")
    for trial in X:
        data = _matrix(tokens, dtypes, TRIAL_SHAPE[1])
        trial[:] = np.frombuffer(data, dtype="<f8").reshape(TRIAL_SHAPE, order="C")
        if not np.isfinite(trial).all():
            raise ValueError("Non-finite V2.1 taxel sample.")
    for _ in range(TRIAL_COUNT):
        _matrix(tokens, dtypes, 9)  # Robot states are separate and discarded.

    _expect(tokens, "TUPLE", "BUILD")
    _seek(tokens, "values")
    _expect(
        tokens,
        rep_ref,
        "mgr_locs",
        "builtins",
        "slice",
        "STACK_GLOBAL",
        2,
        3,
        1,
        "TUPLE3",
    )
    _descriptor_ref(tokens)
    _expect(
        tokens, "SETITEMS", "EMPTY_DICT", "values", object_ref, "mgr_locs", _FROM_BUFFER
    )
    positions, _ = _vector(tokens, dtypes, "i8", (6,))
    if np.frombuffer(positions, dtype="<i8").tolist() != [0, 1, 3, 4, 5, 6]:
        raise ValueError("Unexpected V2.1 object column order.")
    _seek(tokens, "STOP")
    return {"X": X, "labels": labels, "repetitions": repetitions}


def load_v2(path: Path) -> dict[str, np.ndarray]:
    """Return all 2,700 scans, including Space, in original row and taxel order."""
    with path.open("rb") as source:
        if fstat(source.fileno()).st_size != ARCHIVE_SIZE:
            raise ValueError("V2.1 file size mismatch.")
        if file_digest(source, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("V2.1 SHA-256 mismatch.")
        source.seek(0)
        try:
            return _extract(_tokens(source))
        except StopIteration as exc:
            raise ValueError("Incomplete V2.1 schema.") from exc
