"""Turn a priority list of jobs into a feasible schedule.

This decoder is shared by all algorithms: Greedy, SPT and LPT only differ by
the order they give it, and the metaheuristics will search over orders.
"""
from __future__ import annotations

from typing import Iterable

from .instance import Instance


def list_schedule(inst: Instance, order: Iterable[int]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Serial list scheduling with mold constraints (and unavailability gaps).

    State: ``free[a]``  = time at which machine a becomes free,
           ``ready[k]`` = earliest time mold k can be used again
                          (end of its last use + its unavailability u_k).

    Repeat until every job is placed:
      1. take the machine A that becomes free first (ties -> machine 0), at time t;
      2. a job j could start on A at max(t, ready[mold_j]);
      3. place the first job of the list that can start at t; if none can,
         place the job with the earliest possible start (A stays idle until then).

    Every job starts after its machine and its mold are available, so the
    schedule is always feasible. For instances of type A (u_k = 0) "mold not
    available" simply means "the other machine is using it". O(n^2) worst case.
    """
    n = inst.nb_tasks
    durations, molds = inst.durations, inst.molds
    remaining = list(order)
    assert len(remaining) == n and set(remaining) == set(range(n)), "order must be a permutation"

    free = [0, 0]
    ready = [0] * (inst.nb_molds + 1)
    machine_of = [0] * n
    start_of = [0] * n

    while remaining:
        a = 0 if free[0] <= free[1] else 1
        t = free[a]

        pick, pick_start = 0, None
        for i, job in enumerate(remaining):
            s = ready[molds[job]]
            if s <= t:                       # can start right now: first such job wins
                pick, pick_start = i, t
                break
            if pick_start is None or s < pick_start:
                pick, pick_start = i, s      # otherwise remember the earliest start

        job = remaining.pop(pick)
        end = pick_start + durations[job]
        machine_of[job], start_of[job] = a, pick_start
        free[a] = end
        ready[molds[job]] = end + inst.gap(molds[job])

    return tuple(machine_of), tuple(start_of)
