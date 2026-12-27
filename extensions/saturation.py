"""A dimensionless toy calculation. No parameters are estimated from tissue."""

from fractions import Fraction as F


def nominal(m, alpha):
    """Original fixed head. A tie predicts zero."""
    alpha = F(alpha)
    if alpha <= 0 or m not in (0, 1, 2):
        raise ValueError("Expected positive alpha and m in {0,1,2}")
    return int(-2 * m + 6 * F(m) / (alpha + m) - F(1, 2) > 0), int(m == 2)


def separator(low, high):
    """Return slope and half-gap for an unknown alpha anywhere in [low, high]."""
    low, high = F(low), F(high)
    if not 0 < low <= high:
        raise ValueError("Expected 0 < low <= high")
    slope = 1 / (low + 2)
    half_gap = (1 / (high + 1) - slope) / 2
    if half_gap <= 0:
        raise ValueError(
            "No fixed affine separator handles this interval, even without noise"
        )
    return slope, half_gap


def predict(m, observed_y, low, high):
    if m not in (0, 1, 2):
        raise ValueError("Expected a two-bit input count")
    slope, half_gap = separator(low, high)
    return int(F(observed_y) - slope * m - half_gap > 0), int(m == 2)


if __name__ == "__main__":
    lo, hi = F(3, 5), F(7, 5)
    a, b = separator(lo, hi)
    print(f"alpha in [{lo},{hi}], score = observed_y - ({a})*m - {b}")
    print(
        f"Uniform guarantee for |error| <= epsilon if and only if epsilon < {b} ({float(b):.6f})."
    )
    for m in range(3):
        for alpha in (lo, hi):
            y = m / (alpha + m)
            print(
                f"m={m} alpha={alpha} nominal={nominal(m, alpha)} robust={predict(m, y, lo, hi)}"
            )
