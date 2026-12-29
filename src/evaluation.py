"""Small pure helpers for the experimental evaluation."""
from __future__ import annotations

from bisect import bisect_right
from statistics import mean


def holm(pvalues: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (same order as the input)."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def best_at(trace: list[tuple[int, float]], x: int) -> float:
    """Best value found after ``x`` evaluations. ``trace`` = [(evaluations, best so far)],
    sorted by evaluations; before the first entry the first value is returned."""
    xs = [t[0] for t in trace]
    k = bisect_right(xs, x) - 1
    return trace[max(k, 0)][1]


def mean_curve(traces: list[list[tuple[int, float]]], lower_bounds: list[float], grid: list[int]) -> list[float]:
    """Mean gap to the lower bound (in %) of many runs, at every point of ``grid``."""
    return [mean(100.0 * (best_at(tr, x) - lb) / lb for tr, lb in zip(traces, lower_bounds)) for x in grid]
