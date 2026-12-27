"""Render the holdout XOR ranking figure from the bundled result files."""

from decimal import Decimal
from html import escape
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
METRICS = (("Ordinary XOR", "xor"), ("Balanced XOR", "balanced_xor"))
COLORS = {
    "ink": "#10363c",
    "muted": "#405b5f",
    "positive": "#006b63",
    "negative": "#91452f",
}
TITLE = "The XOR ranking flips under balanced scoring"


def load_runs(root):
    runs = []
    for frequency, folder in ((40, "decoding"), (100, "replication")):
        path = root / folder / "results.json"
        results = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
        models = results["holdout"]["models"]
        direct, dots = models["raw_direct"], models["raw_dots"]
        if direct["n"] != dots["n"]:
            raise ValueError(f"{path}: compared models have different test counts")
        gaps = [(dots[key] - direct[key]) * 100 for _, key in METRICS]
        runs.append((frequency, dots["n"], gaps))
    return runs


def _signed(value, digits=0):
    return f"{value:+.{digits}f}".replace("-", "−") if value else "0"


def render(root):
    runs = load_runs(root)
    description = " ".join(
        f"At {hz} Hz ({count:,} test scans), the dot model minus direct XOR "
        f"was {_signed(ordinary, 2)} percentage points for ordinary accuracy "
        f"and {_signed(balanced, 2)} for balanced accuracy."
        for hz, count, (ordinary, balanced) in runs
    )
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="820" height="320" '
        'viewBox="0 0 820 320" font-family="Arial, sans-serif" role="img" '
        'aria-labelledby="rank-title" aria-describedby="rank-description" xml:lang="en">',
        f'<title id="rank-title">{TITLE}</title>',
        f'<desc id="rank-description">{escape(description)}</desc>',
        '<rect x="0.5" y="0.5" width="819" height="319" rx="16" '
        'fill="#f6f7f2" stroke="#d8e0db"/>',
    ]

    def text(x, y, value, size, color="ink", weight=400, anchor="start"):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{COLORS[color]}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{escape(value)}</text>'
        )

    text(32, 47, TITLE, 29, weight=700)
    text(32, 75, "Dot model minus direct XOR, in percentage points", 17, "muted")

    zero = 520
    # Round the symmetric scale up in 5-point increments.
    max_gap = max(abs(gap) for _, _, gaps in runs for gap in gaps)
    limit = 5
    while limit < max_gap:
        limit += 5
    points_to_px = Decimal(225) / limit
    for tick in range(-limit, limit + 1, 5):
        x = zero + tick * points_to_px
        if tick:
            out.append(f'<path d="M{x:.2f} 121V263" stroke="#d8e0db"/>')
        text(
            f"{x:.2f}",
            109,
            _signed(tick),
            15,
            "muted",
            700 if tick == 0 else 400,
            "middle",
        )
    out.append('<path d="M32 192H788" stroke="#d8e0db"/>')

    for group_index, (hz, count, gaps) in enumerate(runs):
        first_y = 137 + group_index * 76
        text(32, first_y + 12, f"{hz} Hz", 20, weight=700)
        text(32, first_y + 34, f"{count:,} test scans", 15, "muted")
        for index, ((label, _), gap) in enumerate(zip(METRICS, gaps, strict=True)):
            y = first_y + index * 34
            text(158, y + 5, label, 16, weight=700)
            end = zero + gap * points_to_px
            color = "positive" if gap > 0 else "negative" if gap < 0 else "muted"
            out.append(
                f'<path d="M{zero} {y}H{end:.2f}" '
                f'stroke="{COLORS[color]}" stroke-width="18"/>'
            )
            label_x = end + (10 if gap >= 0 else -10)
            text(
                f"{label_x:.2f}",
                y + 6,
                _signed(gap, 2),
                17,
                color,
                700,
                "start" if gap >= 0 else "end",
            )

    out.append(f'<path d="M{zero} 121V263" stroke="#607c77" stroke-width="2"/>')
    text(zero - 14, 292, "− Direct XOR leads", 16, "negative", 700, "end")
    text(zero + 14, 292, "+ Dot model leads", 16, "positive", 700)
    return "\n".join(out + ["</svg>"]) + "\n"


def main():
    (ROOT / "docs" / "ranking.svg").write_text(
        render(ROOT), encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
