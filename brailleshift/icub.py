"""Frozen iCub transfer study. Only recorded touch values enter the feature transforms."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from extensions.icub_check import ARCHIVE_SHA256, NOTICE, load_icub
from .data import CUBE
from .icub_figure import comparison
from .model import ALPHA, PAIRS, PRIMARY, bits, decisions, fit, gates, quartets, splits

ROOT = Path(__file__).resolve().parents[1]
LOCK_SHA = "a21c7521a1d37b26d28a6c150508df4cf82dfed2c81c7bd9ae1e1528e4588d29"
PLAN_SHA = "58617f623ae1ca7f436b13f23ea855e826752dfed3e5d2d2ed495e0d8d1a4711"
NAMES = ("A", "G", "AT", "AD", "AD_perm")
PERMUTATION = np.random.default_rng(752).permutation(12)


def check_plan():
    for file, digest in [("analysis-lock.json", LOCK_SHA), ("transfer.md", PLAN_SHA)]:
        raw = (ROOT / "docs" / file).read_bytes().replace(b"\r\n", b"\n")
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f"Frozen protocol changed in {file}")
    spec = json.loads((ROOT / "docs/analysis-lock.json").read_text(encoding="utf-8"))
    if (
        spec["sha256"],
        spec["letters"],
        spec["groups"],
        spec["alpha"],
        tuple(spec["pair"]),
    ) != (ARCHIVE_SHA256, CUBE, quartets(PRIMARY), ALPHA, PRIMARY):
        raise ValueError("Data or model disagrees with frozen protocol.")
    return spec


def features(X, offset_ms=0.0):
    """Per-scan total changes A, weighted times T, global time G and deviations D."""
    x = np.asarray(X, dtype=float)
    if x.ndim != 3 or x.shape[1:] != (51, 12) or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected finite scans with shape (N, 51, 12).")
    if not np.isfinite(float(offset_ms)):
        raise ValueError("Non-finite timestamp offset.")
    change = np.abs(np.diff(x, axis=1))
    times = 25.0 * np.arange(1, 51) + float(offset_ms)
    a = change.sum(axis=1)
    moments = (change * times[None, :, None]).sum(axis=1)
    total = a.sum(axis=1, keepdims=True)
    g = np.divide(
        moments.sum(axis=1, keepdims=True),
        total,
        out=np.zeros_like(total),
        where=total > 0,
    )
    t = np.divide(moments, a, out=np.broadcast_to(g, a.shape).copy(), where=a > 0)
    return a, t, g, t - g


def arms(X, offset_ms=0.0):
    a, t, g, d = features(X, offset_ms)
    return {
        "A": a,
        "G": g,
        "AT": np.c_[a, t],
        "AD": np.c_[a, d],
        "AD_perm": np.c_[a, d[:, PERMUTATION]],
    }


def verdict(totals):
    """Integer thresholds avoid ambiguous ties from floating-point subtraction."""
    best = max(NAMES[:3], key=lambda k: totals[k]["xor_correct"])
    ref, trial = totals[best], totals["AD"]
    dx = trial["xor_correct"] - ref["xor_correct"]
    dj = trial["joint_correct"] - ref["joint_correct"]
    wins = sum(int(x > y) for x, y in zip(trial["groups"], ref["groups"], strict=True))
    return dict(
        baseline=best,
        xor_gain=dx,
        joint_gain=dj,
        wins=wins,
        passed=bool(dx >= 160 and wins >= 3 and dj >= -64),
    )


def stats(truth, pred):
    correct = truth == pred
    y = truth[:, 1]
    recalls = [correct[y == c, 1].mean() for c in (0, 1) if np.any(y == c)]
    return dict(
        n=len(y),
        xor_correct=int(correct[:, 0].sum()),
        joint_correct=int(correct.all(1).sum()),
        xor=float(correct[:, 0].mean()),
        joint=float(correct.all(1).mean()),
        and_bal=float(np.mean(recalls)),
        invalid=int(pred.all(1).sum()),
    )


def explain(labels, reps, x, truth, scores):
    pred = decisions(scores)
    wrong = np.flatnonzero(pred[:, 0] != truth[:, 0])
    if not len(wrong):
        wrong = np.flatnonzero((pred != truth).any(1))
    if not len(wrong):
        return None
    i = int(wrong[0])
    group, tr, _ = next(f for f in splits(labels, PRIMARY) if f[2][i])
    predict = fit(x[tr], labels[tr], truth[tr])
    mean = x[tr].mean(axis=0)
    # For an affine score each change from the training mean contributes additively.
    base = predict(mean[None, :])[0]
    terms = predict(mean + np.diag(x[i] - mean)) - base
    np.testing.assert_allclose(base + terms.sum(0), scores[i], rtol=0, atol=1e-9)
    return dict(
        letter=str(labels[i]),
        repetition=int(reps[i]),
        group=group,
        target=truth[i].tolist(),
        decision=pred[i].tolist(),
        scores=scores[i].tolist(),
        base=base.tolist(),
        features=x[i].tolist(),
        training_mean=mean.tolist(),
        terms=terms.tolist(),
    )


def evaluate_pair(labels, matrices, pair):
    truth = gates(bits(labels, pair))
    folds, totals, scores, by_letter = [], {}, {}, []
    for name, x in matrices.items():
        out = np.zeros((len(labels), 2))
        coverage = np.zeros(len(labels), int)
        groups = []
        for group, tr, te in splits(labels, pair):
            if tr.sum() != 2400 or te.sum() != 800 or set(labels[tr]) & set(labels[te]):
                raise ValueError("Invalid holdout.")
            out[te] = fit(x[tr], labels[tr], truth[tr])(x[te])
            coverage[te] += 1
            item = stats(truth[te], decisions(out[te]))
            folds.append(
                dict(pair="".join(map(str, pair)), arm=name, group=group, **item)
            )
            groups.append(item["xor_correct"])
        if not np.all(coverage == 1) or not np.isfinite(out).all():
            raise ValueError("Invalid score or trial coverage.")
        scores[name] = out
        pred = decisions(out)
        totals[name] = dict(**stats(truth, pred), groups=groups)
        if pair == PRIMARY:
            for letter in CUBE:
                mask = labels == letter
                counts = stats(truth[mask], pred[mask])
                counts["and_accuracy"] = counts.pop("and_bal")
                by_letter.append(dict(arm=name, letter=letter, **counts))
    np.testing.assert_allclose(scores["AD"], scores["AD_perm"], atol=1e-10, rtol=0)
    np.testing.assert_array_equal(decisions(scores["AD"]), decisions(scores["AD_perm"]))
    return truth, scores, totals, folds, by_letter


def test_clock_shift(x, labels, matrices, truth, predictions):
    """Exploratory intervention. Refit on the original training rows only."""
    report = {}
    for shift in (-100, 100):
        shifted = arms(x, offset_ms=shift)
        report[str(shift)] = row = {}
        for name, original in matrices.items():
            perturbed = np.empty_like(truth)
            for _, tr, te in splits(labels, PRIMARY):
                predict = fit(original[tr], labels[tr], truth[tr])
                perturbed[te] = decisions(predict(shifted[name][te]))
            changed = perturbed != predictions[name]
            row[name] = dict(
                xor_changes=int(changed[:, 0].sum()),
                any_changes=int(changed.any(1).sum()),
                xor_correct=int((perturbed[:, 0] == truth[:, 0]).sum()),
            )
            if name in ("A", "AD", "AD_perm") and changed.any():
                raise ArithmeticError("Unexpected dependence on clock origin.")
    return report


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(archive, folder):
    spec = check_plan()
    data = load_icub(archive)
    keep = np.isin(data["labels"], list(CUBE))
    x, labels, reps = (data[k][keep] for k in ("X", "labels", "repetitions"))
    if len(x) != 3200 or any(
        sorted(reps[labels == letter]) != list(range(200)) for letter in CUBE
    ):
        raise ValueError("Expected 200 repetitions for each of 16 letters.")
    matrices = arms(x)
    a = matrices["A"]
    offsets = {}
    for shift in (-100, 100):
        d = features(x, shift)[3]
        diff = float(np.abs(d - matrices["AD"][:, 12:]).max())
        if diff > 1e-9:
            raise ArithmeticError("Timestamp invariance failed.")
        offsets[str(shift)] = diff
    results = dict(
        source=NOTICE,
        plan=spec,
        plan_sha256=PLAN_SHA,
        lock_sha256=LOCK_SHA,
        n=len(x),
        permutation=PERMUTATION.tolist(),
        offset_error_ms=offsets,
        flat_channels=int((a == 0).sum()),
        flat_scans=int((a == 0).all(1).sum()),
        scans_with_inactive=int((a == 0).any(1).sum()),
        pairs={},
    )
    all_folds = []
    for pair in (PRIMARY, *(p for p in PAIRS if p != PRIMARY)):
        truth, scores, totals, folds, letters = evaluate_pair(labels, matrices, pair)
        all_folds.extend(folds)
        results["pairs"]["".join(map(str, pair))] = totals
        if pair == PRIMARY:
            primary_letters = letters
            results["verdict"] = verdict(totals)
            results["failure"] = explain(
                labels, reps, matrices["AD"], truth, scores["AD"]
            )
            predictions = {k: decisions(v) for k, v in scores.items()}
            results["exploratory_shift"] = test_clock_shift(
                x, labels, matrices, truth, predictions
            )
            group_of = {letter: g for g in quartets() for letter in g}
            rows = []
            for i, letter in enumerate(labels):
                row = dict(
                    group=group_of[letter],
                    letter=letter,
                    repetition=int(reps[i]),
                    xor_target=int(truth[i, 0]),
                    and_target=int(truth[i, 1]),
                )
                for k, v in predictions.items():
                    row[k + "_xor"] = int(v[i, 0])
                    row[k + "_and"] = int(v[i, 1])
                rows.append(row)
    folder.mkdir(exist_ok=True, parents=True)
    write_csv(folder / "scores.csv", all_folds)
    write_csv(folder / "letters.csv", primary_letters)
    write_csv(folder / "predictions.csv", rows)
    (folder / "results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (folder / "NOTICE.txt").write_text(
        NOTICE + "\nDerived features, predictions and scores by BrailleShift.\n",
        encoding="utf-8",
    )
    (folder / "comparison.svg").write_text(comparison(results), encoding="utf-8")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/icub"))
    args = parser.parse_args()
    try:
        results = run(args.archive, args.out)
    except (OSError, ValueError, ArithmeticError) as exc:
        parser.exit(1, f"iCub scoring failed: {exc}\n")
    print(NOTICE)
    for name, row in results["pairs"]["24"].items():
        print(
            f"{name:10} XOR {row['xor']:.3%}   joint {row['joint']:.3%}  {row['groups']}"
        )
    print(results["verdict"])


if __name__ == "__main__":
    main()
