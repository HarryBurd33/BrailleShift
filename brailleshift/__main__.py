"""Command-line entry point for the reference analysis."""

import argparse
import csv
import json
from pathlib import Path

from .data import NOTICE, fetch
from .experiment import run
from .figure import comparison
from .model import DOTS, METRICS


def table(path, records):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def render(result, folder):
    """Write aggregate results only. The report works with networking disabled."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    obj = json.dumps(result, indent=2, allow_nan=False)
    (folder / "results.json").write_text(obj + "\n", encoding="utf-8")
    summary, folds = [], []
    for key, m in result["models"].items():
        summary.append(
            dict(
                model=key,
                features=m["d"],
                n=m["n"],
                seen_xor=m["seen"],
                **{k: m["held"][k] for k in METRICS},
                shift_flip=m["stress"],
                count_contrast=m["equal_count"]["contrast"],
                restriction_xor=m["key_check"],
            )
        )
        folds.extend(dict(model=key, **fold) for fold in m["folds"])
    table(folder / "summary.csv", summary)
    table(folder / "folds.csv", folds)
    (folder / "comparison.svg").write_text(comparison(result["models"]), encoding="utf-8")
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    html = template.replace("__RESULTS__", obj.replace("<", r"\u003c"))
    html = html.replace("__DOTS__", json.dumps(DOTS))
    (folder / "index.html").write_text(html, encoding="utf-8")
    (folder / "NOTICE.txt").write_text(NOTICE + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description="Offline audit of existing organoid / tactile data.")
    p.add_argument("action", choices=["fetch", "run", "report"])
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument(
        "--source",
        type=Path,
        default=Path("example/results.json"),
        help="Existing aggregate file for 'report'.",
    )
    args = p.parse_args()
    if args.action == "fetch":
        fetch(args.data)
        return
    if args.action == "report":
        r = json.loads(args.source.read_text(encoding="utf-8"))
    else:
        r = run(args.data)
    render(r, args.out)
    print(NOTICE)
    print(f"{'View':30} {'Seen XOR':>10} {'New XOR':>10} {'New joint':>11}")
    for v in r["models"].values():
        print(
            f"{v['label']:30} {v['seen']:10.2%} {v['held']['xor']:10.2%} {v['held']['joint']:11.2%}"
        )
    print("Wrote", args.out / "index.html")


if __name__ == "__main__":
    main()
