"""Simulated Annealing over priority lists.

Representation : a permutation of the jobs (priority list), decoded into a
                 feasible schedule by ``src.decoder.list_schedule``.
Start          : the best of the Greedy / SPT / LPT orders, so the result is
                 never worse than the best constructive heuristic.
Neighbourhood  : swap two jobs, move one job elsewhere in the list, or move the
                 job that finishes last (the critical job) earlier in the list.
Acceptance     : always if not worse, otherwise with probability exp(-delta/T).
Cooling        : geometric from T0 to Tf over the evaluation budget, with
                 T0 = t0_factor * mean duration (the scale of a typical move).
Stopping       : budget of ``iterations`` evaluations, or as soon as the makespan
                 equals the lower bound (then it is optimal).
Seeding        : one RNG per instance, derived from (seed, instance key), so runs
                 are reproducible whatever the order or the number of workers.
"""
from __future__ import annotations

import math
import random

from .base import Scheduler
from .instance import Instance
from .search_utils import evaluate, initial_solution, propose


class SimulatedAnnealing(Scheduler):
    name = "SA"

    def __init__(self, iterations: int = 2000, t0_factor: float = 0.3, tf_factor: float = 0.005,
                 p_swap: float = 0.25, p_insert: float = 0.25, seed: int = 0):
        # remaining probability (1 - p_swap - p_insert) goes to the critical-job move
        self.iterations, self.t0_factor, self.tf_factor = iterations, t0_factor, tf_factor
        self.p_swap, self.p_insert, self.seed = p_swap, p_insert, seed
        self.trace = None      # set to a list to record (evaluations, best makespan) at each improvement

    def describe(self) -> str:
        return (f"iterations={self.iterations}, t0_factor={self.t0_factor}, "
                f"tf_factor={self.tf_factor}, moves(swap/insert/critical)="
                f"{self.p_swap}/{self.p_insert}/{1 - self.p_swap - self.p_insert:.2f}, seed={self.seed}")

    def _schedule(self, inst: Instance):
        n, lb = inst.nb_tasks, inst.lower_bound
        rng = random.Random(f"{self.seed}-{inst.key}")

        best = initial_solution(inst)
        cur_cost, cur_order, _, _, cur_last = best
        best_cost, best_machines, best_starts = best[0], best[2], best[3]
        if self.trace is not None:
            self.trace.append((3, best_cost))               # 3 evaluations: the constructive start

        if best_cost == lb or n < 2:
            return best_machines, best_starts

        t0 = max(self.t0_factor * (inst.total_duration / n), 1e-9)
        tf = t0 * self.tf_factor
        cooling = (tf / t0) ** (1.0 / max(1, self.iterations - 1))
        temp = t0

        for it in range(self.iterations):
            cand, _ = propose(cur_order, cur_last, rng, self.p_swap, self.p_insert)

            cost, last, machines, starts = evaluate(inst, cand)
            delta = cost - cur_cost
            if delta <= 0 or rng.random() < math.exp(-delta / temp):
                cur_order, cur_cost, cur_last = cand, cost, last
                if cost < best_cost:
                    best_cost, best_machines, best_starts = cost, machines, starts
                    if self.trace is not None:
                        self.trace.append((3 + it + 1, cost))
                    if best_cost == lb:
                        break
            temp *= cooling

        return best_machines, best_starts
