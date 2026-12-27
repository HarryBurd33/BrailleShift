"""Compare two aggregate reports, allowing only tiny numeric variation."""

import json
import math
import sys
from pathlib import Path


def compare(a, b, key="root"):
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            raise ValueError(f"Different keys in {key}: {set(a) ^ set(b)}")
        for field, value in a.items():
            compare(value, b[field], key + "." + field)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            raise ValueError(f"Different lengths at {key}")
        for i, (u, v) in enumerate(zip(a, b)):
            compare(u, v, f"{key}[{i}]")
    elif type(a) is float and type(b) is float:
        if not math.isclose(a, b, abs_tol=1e-8, rel_tol=1e-10):
            raise ValueError(f"Different estimates at {key}: {a} and {b}")
    elif type(a) is not type(b) or a != b:
        raise ValueError(f"Mismatch at {key}: {a} and {b}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(
            "Usage: python verification/compare.py REFERENCE.json NEW.json"
        )
    compare(
        *(json.loads(Path(name).read_text(encoding="utf-8")) for name in sys.argv[1:])
    )
    print(
        "PASS: identical structure, exact discrete results, matching floating values."
    )
