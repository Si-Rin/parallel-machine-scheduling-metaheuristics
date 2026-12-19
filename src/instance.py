"""Instance data model and file loaders (instances of type A and B).

Problem P2 | mold, unavailability | Cmax
  * exactly 2 identical machines;
  * every job j has a duration p_j and needs one mold (its mold id);
  * two jobs that use the same mold can never run at the same time;
  * (instances B only) after each use of mold k, that mold is unavailable
    for u_k time units: if job i then job j use mold k, then
        start_j >= end_i + u_k
    (assumption: it applies whatever machine the two jobs run on).
    Instances A are the special case u_k = 0 for every mold;
  * goal: minimise the makespan (completion time of the last job).

Instance file: a first line with the announced number of instances, then one
block per instance:
    n  nb_molds  class  id
    p_1 ... p_n              durations
    mold_1 ... mold_n        mold of each job (values in 1..nb_molds)
    u_1 ... u_nb_molds       (type B only) unavailability after each use of each mold
"""
from __future__ import annotations

import math
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Optional

NB_MACHINES = 2


@dataclass(frozen=True)
class Instance:
    nb_tasks: int
    nb_molds: int
    class_id: int
    instance_id: int
    durations: tuple[int, ...]
    molds: tuple[int, ...]
    unavailability: tuple[int, ...] = ()   # u_k for mold k+1; empty = all zeros (type A)
    # Values read from the B&B result file of type A (optional):
    file_bound: Optional[int] = None
    file_flag: Optional[int] = None
    file_time: Optional[float] = None

    nb_machines: ClassVar[int] = NB_MACHINES

    @property
    def key(self) -> tuple[int, int, int, int]:
        return (self.nb_tasks, self.nb_molds, self.class_id, self.instance_id)

    @property
    def total_duration(self) -> int:
        return sum(self.durations)

    def gap(self, mold: int) -> int:
        """Unavailability u_k of a mold (0 for instances of type A)."""
        return self.unavailability[mold - 1] if self.unavailability else 0

    @property
    def mold_loads(self) -> dict[int, int]:
        loads: Counter = Counter()
        for duration, mold in zip(self.durations, self.molds):
            loads[mold] += duration
        return dict(loads)

    @property
    def basic_bound(self) -> int:
        """max(longest job, ceil(total / 2)): ignores the molds."""
        return max(max(self.durations), math.ceil(self.total_duration / NB_MACHINES))

    @property
    def mold_bound(self) -> int:
        """Jobs of one mold run strictly one after another, with a gap u_k
        between two consecutive uses: Cmax >= load_k + (count_k - 1) * u_k."""
        counts = Counter(self.molds)
        return max(load + (counts[k] - 1) * self.gap(k) for k, load in self.mold_loads.items())

    @property
    def lower_bound(self) -> int:
        return max(self.basic_bound, self.mold_bound)


def load_bounds(path: str | Path) -> dict[tuple[int, int, int, int], tuple[int, int, float]]:
    """Read the B&B result file of type A: ``n molds class id bound flag time``."""
    bounds: dict[tuple[int, int, int, int], tuple[int, int, float]] = {}
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            parts = line.split()
            if not parts:
                continue
            if len(parts) < 7:
                raise ValueError(f"{path}:{lineno}: expected 7 columns, got {len(parts)}")
            key = tuple(int(p) for p in parts[:4])
            bounds[key] = (int(parts[4]), int(parts[5]), float(parts[6]))
    return bounds


def _detect_kind(body: list[str]) -> str:
    """'A' (3 lines per instance) or 'B' (4 lines): in a B file, line 5 of the
    body is the next instance's header (4 integers); in an A file it is a list
    of durations (n >= 15 values)."""
    if len(body) == 3:
        return "A"
    if len(body) == 4:
        return "B"
    return "B" if len(body[4].split()) == 4 else "A"


def load_instances(path: str | Path, bounds_path: str | Path | None = None,
                   kind: str | None = None) -> list[Instance]:
    """Read an instance file of type A or B (auto-detected unless ``kind`` is given)."""
    bounds = load_bounds(bounds_path) if bounds_path else {}
    with open(path, encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]

    announced = int(lines[0])
    body = lines[1:]
    kind = kind or _detect_kind(body)
    size = 4 if kind == "B" else 3
    if len(body) % size != 0:
        raise ValueError(f"{path}: body has {len(body)} lines, not a multiple of {size}")

    instances: list[Instance] = []
    for i in range(0, len(body), size):
        n, nb_molds, cls, idx = (int(x) for x in body[i].split()[:4])
        durations = tuple(int(x) for x in body[i + 1].split())
        molds = tuple(int(x) for x in body[i + 2].split())
        unavail = tuple(int(x) for x in body[i + 3].split()) if kind == "B" else ()
        where = f"instance {(n, nb_molds, cls, idx)}"
        if len(durations) != n or len(molds) != n:
            raise ValueError(f"{where}: expected {n} values per line")
        if any(not 1 <= k <= nb_molds for k in molds):
            raise ValueError(f"{where}: mold id outside 1..{nb_molds}")
        if kind == "B" and len(unavail) != nb_molds:
            raise ValueError(f"{where}: expected {nb_molds} unavailability values")
        fb, flag, ftime = bounds.get((n, nb_molds, cls, idx), (None, None, None))
        instances.append(Instance(n, nb_molds, cls, idx, durations, molds, unavail, fb, flag, ftime))

    if len(instances) != announced:
        warnings.warn(f"{path}: header announces {announced} instances but the file contains "
                      f"{len(instances)}", stacklevel=2)
    return instances
