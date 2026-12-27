"""Generate the README comparison from the same results as the report."""

from html import escape


def comparison(models):
    rows = ["response", "input", "relative", "delay", "products"]
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="404" '
        'viewBox="0 0 1000 404" font-family="Arial, sans-serif" fill="#10363c" '
        'role="img" aria-labelledby="title desc">',
        '<title id="title">Sum bit accuracy on familiar and unseen Braille letters</title>',
        '<desc id="desc">The held-out letter test changes the ranking of the models.</desc>',
        '<rect width="1000" height="404" rx="15" fill="#f6f7f2"/>',
    ]

    def text(x, y, value, size=19, color="#10363c", weight=400, anchor="start"):
        out.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
            f'font-weight="{weight}" fill="{color}">{escape(value)}</text>'
        )

    text(32, 43, "How much depends on the test letters?", 28, weight=700)
    text(32, 75, "Sum bit accuracy   /   16 letters   /   dots 2 and 4", 17, "#52676d")
    for i in (0, 25, 50, 75, 100):
        x = 305 + i * 4.45
        color = "#95a8a6" if i == 50 else "#d8e0db"
        out.append(f'<path d="M{x} 125v217" stroke="{color}" stroke-width="1.5"/>')
        text(x, 112, str(i) + "%", 14, "#52676d", anchor="middle")
    text(865, 112, "Familiar", 16, "#3850ae", 700, "end")
    text(966, 112, "Unseen", 16, "#006b63", 700, "end")
    for j, key in enumerate(rows):
        m = models[key]
        y = 145 + 44 * j
        a, b = m["seen"], m["held"]["xor"]
        x, z = 305 + a * 445, 305 + b * 445
        text(32, y + 6, m["label"], 18, weight=700 if j == 0 else 400)
        out.append(f'<path d="M{x} {y}H{z}" stroke="#a9c6bc" stroke-width="5"/>')
        for cx, color, val, tx in ((x, "#3850ae", a, 865), (z, "#006b63", b, 966)):
            out.append(
                f'<circle cx="{cx}" cy="{y}" r="7" fill="{color}" stroke="white"/>'
            )
            text(tx, y + 6, f"{val:.1%}", 19, color, 700, "end")
    text(
        32,
        377,
        "Equal weight per letter. A constant answer scores 50%. Source data from the University of Bristol.",
        16,
        "#52676d",
    )
    return "\n".join(out + ["</svg>"]) + "\n"
