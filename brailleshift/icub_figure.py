"""Render held-out iCub XOR score differences from the scored results."""

from html import escape


def _signed(value):
    return f"{value:+d}".replace("-", "−") if value else "0"


def comparison(results):
    plan = results["plan"]
    pair = plan["pair"]
    scores = results["pairs"]["".join(map(str, pair))]
    groups = plan["groups"]
    deltas = [
        candidate - baseline
        for candidate, baseline in zip(
            scores["AD"]["groups"], scores["G"]["groups"], strict=True
        )
    ]
    net = scores["AD"]["xor_correct"] - scores["G"]["xor_correct"]
    wins = sum(delta > 0 for delta in deltas)
    win_text = f"AD led in {wins} of {len(groups)} groups."
    at_total = scores["AT"]["xor_correct"]
    g_total = scores["G"]["xor_correct"]
    at_text = (
        f"AT tied G at {g_total:,} correct"
        if at_total == g_total
        else f"AT scored {at_total:,} correct and G scored {g_total:,}"
    )
    scans = len(groups[0]) * plan["per_letter"]
    dots = " and ".join(map(str, pair))
    title = f"Centered timing vs. global time  ·  {_signed(net)} correct XOR answers"
    group_summary = ", ".join(
        f"{group} {_signed(delta)}" for group, delta in zip(groups, deltas, strict=True)
    )
    description = (
        f"Held-out iCub letter groups, dots {dots}, {scans:,} scans per group. "
        f"AD minus G correct XOR counts: {group_summary}. "
        f"{win_text} {at_text} out of {results['n']:,} scans."
    )
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="420" '
        'viewBox="0 0 1000 420" font-family="Arial, sans-serif" fill="#10363c" '
        'role="img" aria-labelledby="icub-title icub-description">',
        f'<title id="icub-title">{escape(title)}</title>',
        f'<desc id="icub-description">{escape(description)}</desc>',
        '<rect width="1000" height="420" rx="15" fill="#f6f7f2"/>',
    ]

    def text(x, y, value, size=20, color="#10363c", weight=400, anchor="start"):
        out.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
            f'font-weight="{weight}" fill="{color}">{escape(value)}</text>'
        )

    text(32, 49, title, 30, weight=700)
    text(
        32,
        82,
        f"iCub tactile Braille  ·  Dots {dots}  ·  {scans:,} scans per group",
        20,
    )
    text(32, 130, "Held-out letters", 18, "#52676d", 700)
    text(
        568,
        126,
        "Change in correct XOR predictions (AD − G)",
        18,
        "#52676d",
        700,
        "middle",
    )
    zero_x = 568
    limit = max(20, 20 * ((max(map(abs, deltas)) + 19) // 20))
    half_width = 316
    for i in range(-4, 5):
        x = zero_x + i * half_width // 4
        stroke = "#78928d" if i == 0 else "#d8e0db"
        width = 2 if i == 0 else 1
        out.append(f'<path d="M{x} 166V349" stroke="{stroke}" stroke-width="{width}"/>')
        if i in (-4, -2, 0, 2, 4):
            text(x, 154, _signed(i * limit // 4), 16, "#52676d", anchor="middle")

    for index, (group, delta) in enumerate(zip(groups, deltas, strict=True)):
        y = 190 + index * 44
        end = zero_x + delta * half_width / limit
        color = "#006b63" if delta > 0 else "#855143"
        text(32, y + 7, group, 22, weight=700)
        if delta:
            out.append(
                f'<path d="M{zero_x} {y}H{end:.2f}" stroke="{color}" stroke-width="19"/>'
            )
        label_x = end + (12 if delta >= 0 else -12)
        text(
            round(label_x, 2),
            y + 7,
            _signed(delta),
            21,
            color,
            700,
            "start" if delta >= 0 else "end",
        )

    out.append('<path d="M32 365H968" stroke="#d8e0db"/>')
    text(32, 396, f"{win_text} {at_text} out of {results['n']:,} scans.", 20)
    return "\n".join(out + ["</svg>"]) + "\n"
