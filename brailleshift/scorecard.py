"""Validate scan-level evidence and compute the ten-letter scorecard."""

from collections import Counter
from fractions import Fraction
from string import ascii_uppercase

from extensions.icub_check import ARCHIVE_SHA256, NOTICE
from .data import CUBE
from .model import DOTS, quartets
from .records import read_rows

HOLDOUT = "IJSTUVWXYZ"
PLAN_HASH = "f62fa949d6ff0e86f8236448a2cb2bc29a30aeeee9c80de832bd9072f7a286fe"
VIEWS = ("A", "AD", "sorted", "raw")
ARMS = tuple(
    f"{view}_{method}"
    for view in VIEWS
    for method in (
        ("direct", "dots", "count", "quadratic")
        if view in ("AD", "raw")
        else ("direct", "dots")
    )
)
KEYS = ("split", "group", "letter", "repetition")
TARGETS = ("dot2", "dot4", "xor_target", "and_target")
REPLICATION_VIEWS = ("A", "raw")
REPLICATION_ARMS = tuple(
    f"{v}_{m}" for v in REPLICATION_VIEWS for m in ("direct", "dots")
)


def prediction_fields(views, arms):
    columns = []
    for view in views:
        columns.extend((f"{view}_dot2", f"{view}_dot4"))
        for arm in arms:
            if arm.startswith(view + "_"):
                columns.extend((f"{arm}_xor", f"{arm}_and"))
    return tuple(columns)


def load_rows(path, *, replication=False):
    views, arms = (
        (REPLICATION_VIEWS, REPLICATION_ARMS) if replication else (VIEWS, ARMS)
    )
    predictions = prediction_fields(views, arms)
    rows = []
    for row in read_rows(path, (*KEYS, *TARGETS, *predictions)):
        for key in (*TARGETS, *predictions):
            if row[key] not in ("0", "1"):
                raise ValueError(f"Non-binary {key} in {path}.")
            row[key] = int(row[key])
        rep = row["repetition"]
        if not rep.isascii() or not rep.isdecimal() or rep != str(int(rep)):
            raise ValueError("Invalid repetition.")
        row["repetition"] = int(rep)
        rows.append(row)
    validate(rows, replication=replication)
    return rows


def validate(rows, *, replication=False):
    if replication:
        letters, repetitions, views, arms = (
            HOLDOUT,
            100,
            REPLICATION_VIEWS,
            REPLICATION_ARMS,
        )
    else:
        letters, repetitions, views, arms = ascii_uppercase, 200, VIEWS, ARMS
    predictions = prediction_fields(views, arms)
    if len(rows) != len(letters) * repetitions:
        raise ValueError("Incomplete prediction table.")
    group_of = {c: g for g in (*quartets(), HOLDOUT) for c in g}
    for i, row in enumerate(rows):
        letter = letters[i // repetitions]
        split = "cube" if letter in CUBE else "holdout"
        if tuple(row[k] for k in KEYS) != (
            split,
            group_of[letter],
            letter,
            i % repetitions,
        ):
            raise ValueError(f"Wrong prediction key at row {i}.")
        x, y = int("2" in DOTS[letter]), int("4" in DOTS[letter])
        if tuple(row[k] for k in TARGETS) != (x, y, x ^ y, x & y):
            raise ValueError(f"Wrong targets at row {i}.")
        if any(row[k] not in (0, 1) for k in predictions):
            raise ValueError(f"Non-binary prediction at row {i}.")
        for view in views:
            a, b = row[view + "_dot2"], row[view + "_dot4"]
            if (a ^ b, a & b) != pair(row, view + "_dots"):
                raise ValueError(f"Inconsistent dot composition at row {i}.")
        if not replication and any(
            pair(row, v + "_count") == (1, 1) for v in ("AD", "raw")
        ):
            raise ValueError(f"Invalid count output at row {i}.")


def pair(row, arm):
    return row[arm + "_xor"], row[arm + "_and"]


def metrics(rows, arm):
    n = len(rows)
    confusion = Counter((r["xor_target"], r[arm + "_xor"]) for r in rows)
    tp, tn = confusion[1, 1], confusion[0, 0]
    pos, neg = tp + confusion[1, 0], tn + confusion[0, 1]
    joint = sum(pair(r, arm) == (r["xor_target"], r["and_target"]) for r in rows)
    invalid = sum(pair(r, arm) == (1, 1) for r in rows)
    result = dict(
        n=n,
        positives=pos,
        negatives=neg,
        tp=tp,
        tn=tn,
        xor_correct=tp + tn,
        xor=(tp + tn) / n,
        joint_correct=joint,
        joint=joint / n,
        invalid=invalid,
    )
    if pos and neg:
        result.update(
            positive_recall=tp / pos,
            negative_recall=tn / neg,
            balanced_xor=(tp / pos + tn / neg) / 2,
        )
    return result


def dot_errors(rows, view):
    counts = Counter(
        (r[view + "_dot2"] != r["dot2"], r[view + "_dot4"] != r["dot4"]) for r in rows
    )
    return dict(
        neither=counts[False, False],
        only2=counts[True, False],
        only4=counts[False, True],
        both=counts[True, True],
    )


def paired(rows):
    outcomes = Counter(
        (r["raw_direct_xor"] == r["xor_target"], r["raw_dots_xor"] == r["xor_target"])
        for r in rows
    )
    return dict(
        both_right=outcomes[True, True],
        corrected=outcomes[False, True],
        introduced=outcomes[True, False],
        both_wrong=outcomes[False, False],
    )


def summarize(rows, arms=ARMS, views=VIEWS):
    by_letter = {}
    for letter in sorted({r["letter"] for r in rows}):
        subset = [r for r in rows if r["letter"] == letter]
        results = {a: metrics(subset, a) for a in arms}
        by_letter[letter] = dict(
            group=subset[0]["group"],
            target=[subset[0][k] for k in TARGETS],
            xor_correct={a: results[a]["xor_correct"] for a in arms},
            joint_correct={a: results[a]["joint_correct"] for a in arms},
            paired=paired(subset),
            dot_errors=dot_errors(subset, "raw"),
        )
    return dict(
        models={a: metrics(rows, a) for a in arms},
        letters=by_letter,
        paired=paired(rows),
        dot_errors={v: dot_errors(rows, v) for v in views},
    )


def verdict(models, repetitions=200):
    """The published rule uses exact integer counts, even at the boundary."""

    if repetitions not in (100, 200):
        raise ValueError("Unexpected cohort size.")
    denominator = 42 * repetitions
    constant = denominator // 2
    required_gain = denominator // 20
    required_joint = 5 * repetitions

    def numerator(name):
        m = models[name]
        if (m["positives"], m["negatives"]) != (3 * repetitions, 7 * repetitions):
            raise ValueError("Wrong class balance on the ten-letter test.")
        return 7 * m["tp"] + 3 * m["tn"]

    candidate = numerator("raw_dots")
    direct = numerator("raw_direct")
    gain = candidate - max(direct, constant)
    joint = models["raw_dots"]["joint_correct"]
    return dict(
        denominator=denominator,
        candidate=candidate,
        direct=direct,
        constant=constant,
        gain=gain,
        required_gain=required_gain,
        joint_correct=joint,
        required_joint=required_joint,
        passed=gain >= required_gain and joint >= required_joint,
    )


def sensitivity(models, letters):
    """Reweight fixed holdout decisions. No model is fitted or selected here."""
    direct, dots = models["raw_direct"], models["raw_dots"]
    per_letter = direct["n"] // len(letters)
    delta_pos = Fraction(dots["tp"] - direct["tp"], dots["positives"])
    delta_neg = Fraction(dots["tn"] - direct["tn"], dots["negatives"])
    # Solve p * delta_pos + (1-p) * delta_neg = 0.
    crossover = None
    if delta_pos != delta_neg:
        p = delta_neg / (delta_neg - delta_pos)
        if 0 <= p <= 1:
            crossover = [p.numerator, p.denominator]

    def omit(letter):
        per_class = [[], []]
        for c, detail in letters.items():
            if c != letter:
                hits = detail["xor_correct"]
                per_class[detail["target"][2]].append(
                    (hits["raw_dots"] - hits["raw_direct"]) / per_letter
                )
        return sum(sum(values) / len(values) for values in per_class) / 2

    return dict(
        positive_share_at_tie=crossover,
        balanced_gap_without={c: omit(c) for c in letters},
    )


def check_scan_audit(audit, *, repetitions):
    """Check the full A–Z input cohort, including the unseen training rows at 100 Hz."""
    if not isinstance(audit, dict) or set(audit) != {"duplicate_rows", "shared_traces"}:
        raise ValueError("Expected exactly two scan audit fields.")
    duplicates, shared = audit["duplicate_rows"], audit["shared_traces"]
    if type(duplicates) is not int or type(shared) is not int:
        raise ValueError("Scan audit counts must be integers.")
    total = len(ascii_uppercase) * repetitions
    # Each shared trace consumes at least one duplicate row and one unique ID.
    if not 0 <= duplicates < total or not 0 <= shared <= min(
        duplicates, total - duplicates, len(HOLDOUT) * repetitions
    ):
        raise ValueError("Inconsistent scan audit counts.")
    # Both studies pin a single archive by hash. Predictions alone cannot
    # establish trace identity. Full archive reproduction checks this invariant.
    if duplicates or shared:
        raise ValueError("Unexpected duplicate or shared trace in pinned scan audit.")


def scorecard(rows, audit):
    check_scan_audit(audit, repetitions=200)
    validate(rows)
    report = dict(
        source=NOTICE,
        archive_sha256=ARCHIVE_SHA256,
        plan_sha256=PLAN_HASH,
        audit=audit,
        n=len(rows),
    )
    for key in ("cube", "holdout"):
        report[key] = summarize([r for r in rows if r["split"] == key])
    held = report["holdout"]
    report["verdict"] = verdict(held["models"])
    report["exploratory"] = sensitivity(held["models"], held["letters"])
    return report
