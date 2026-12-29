"""Building blocks shared by the metaheuristics (SA, Tabu Search, ...).

All of them search over priority lists (permutations of the jobs) decoded by
``src.decoder.list_schedule``, start from the best constructive heuristic and
use the same moves, so that they can be compared fairly.
"""
from __future__ import annotations

import random

from .decoder import list_schedule
from .instance import Instance


def evaluate(inst: Instance, order):
    """Decode an order. Returns (makespan, last-finishing job, machines, starts)."""
    machines, starts = list_schedule(inst, order)
    durations = inst.durations
    last_job = max(range(inst.nb_tasks), key=lambda j: starts[j] + durations[j])
    return starts[last_job] + durations[last_job], last_job, machines, starts


def constructive_orders(inst: Instance) -> list[list[int]]:
    """The three constructive priority lists: LPT, SPT, Greedy (input order)."""
    n, d = inst.nb_tasks, inst.durations
    return [sorted(range(n), key=lambda j: (-d[j], j)),     # LPT first: wins ties
            sorted(range(n), key=lambda j: (d[j], j)),      # SPT
            list(range(n))]                                 # Greedy


def initial_solution(inst: Instance):
    """Best of the Greedy / SPT / LPT orders (ties: LPT, then SPT, then Greedy).
    Returns (cost, order, machines, starts, last_job)."""
    best = None
    for order in constructive_orders(inst):
        cost, last, machines, starts = evaluate(inst, order)
        if best is None or cost < best[0]:
            best = (cost, order, machines, starts, last)
    return best


def propose(order, last_job, rng: random.Random, p_swap: float, p_insert: float):
    """Random neighbour of a priority list.

    * swap    (prob. p_swap)   : exchange two jobs;
    * insert  (prob. p_insert) : move one job to another position;
    * critical (the rest)      : move the job that finishes last to an earlier position.

    Returns (new_order, moved_jobs); ``order`` itself is not modified.
    """
    n = len(order)
    cand = order[:]
    r = rng.random()
    if r < p_swap:
        i, j = rng.sample(range(n), 2)
        moved = (cand[i], cand[j])
        cand[i], cand[j] = cand[j], cand[i]
    elif r < p_swap + p_insert:
        job = cand.pop(rng.randrange(n))
        cand.insert(rng.randrange(n), job)
        moved = (job,)
    else:
        pos = cand.index(last_job)
        if pos == 0:
            job = cand.pop(rng.randrange(n))
            cand.insert(rng.randrange(n), job)
            moved = (job,)
        else:
            cand.insert(rng.randrange(pos), cand.pop(pos))
            moved = (last_job,)
    return cand, moved
