"""Solution type, validation and the interface shared by every algorithm."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass
from time import perf_counter

from .instance import Instance


@dataclass(frozen=True)
class Solution:
    machines: tuple[int, ...]   # machines[job] in {0, 1}
    starts: tuple[int, ...]     # starts[job] = start time of the job
    makespan: int
    elapsed: float = 0.0        # seconds spent by the algorithm
    extra: tuple = ()           # optional (name, value) pairs, e.g. B&B statistics


def build_solution(inst: Instance, machines, starts, elapsed: float = 0.0, extra: tuple = ()) -> Solution:
    makespan = max(s + d for s, d in zip(starts, inst.durations))
    return Solution(tuple(machines), tuple(starts), makespan, elapsed, extra)


def _assert_no_overlap(intervals: list[tuple[int, int, int]], label: str, gap: int = 0) -> None:
    """intervals = (start, end, job). Raise unless consecutive intervals are
    separated by at least ``gap`` time units."""
    intervals.sort()
    for (s1, e1, j1), (s2, e2, j2) in zip(intervals, intervals[1:]):
        assert e1 + gap <= s2, (f"{label}: jobs {j1} [{s1},{e1}) and {j2} [{s2},{e2}) "
                                f"overlap or are closer than the required gap {gap}")


def validate(inst: Instance, sol: Solution) -> None:
    """Independent feasibility check. Raises AssertionError on any violation."""
    n = inst.nb_tasks
    assert len(sol.machines) == n and len(sol.starts) == n, "every job must be scheduled"
    assert all(m in (0, 1) for m in sol.machines), "only machines 0 and 1 exist"
    assert all(s >= 0 for s in sol.starts), "start times must be >= 0"

    by_machine, by_mold = defaultdict(list), defaultdict(list)
    for job in range(n):
        interval = (sol.starts[job], sol.starts[job] + inst.durations[job], job)
        by_machine[sol.machines[job]].append(interval)
        by_mold[inst.molds[job]].append(interval)

    for machine, intervals in by_machine.items():           # one job at a time per machine
        _assert_no_overlap(intervals, f"machine {machine}")
    for mold, intervals in by_mold.items():                 # one use at a time + unavailability gap
        _assert_no_overlap(intervals, f"mold {mold}", inst.gap(mold))

    assert sol.makespan == max(e for iv in by_machine.values() for _, e, _ in iv), "wrong makespan"
    assert sol.makespan >= inst.lower_bound, "makespan below a valid lower bound: bug"


class Scheduler(ABC):
    """Every algorithm implements ``_schedule``; ``solve`` adds timing."""

    name: str = "scheduler"

    @abstractmethod
    def _schedule(self, inst: Instance) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Return (machines, starts)."""

    def solve(self, inst: Instance) -> Solution:
        t0 = perf_counter()
        machines, starts = self._schedule(inst)
        extra = tuple(getattr(self, "info", {}).items())     # set by algorithms that report statistics
        return build_solution(inst, machines, starts, perf_counter() - t0, extra)
