"""Tabu Search over priority lists.

Representation, start, moves and evaluation budget are the same as for the
Simulated Annealing (see ``src.search_utils``), so the two are comparable.

Each iteration:
  1. sample ``neighbors`` random moves of the current list and evaluate them;
  2. move to the best sampled neighbour that is admissible, even if it is worse
     than the current solution (this is what lets the search leave local optima);
  3. the jobs moved become tabu for ``tenure`` iterations (a move touching a tabu
     job is forbidden);
  aspiration: a tabu move is still allowed if it beats the best makespan found.

Budget  : ``iterations`` evaluations in total (so ``iterations // neighbors``
          moves), the same budget as the SA.
Stopping: budget exhausted, or makespan == lower bound (proven optimum).
Tenure  : 3 by default (best of the values tried on the hardest B instances),
          plus a random 0..tenure//2 so that cycles are broken. ``tenure=None``
          adapts it to the size instead: max(2, min(10, n // 5)).
"""
from __future__ import annotations

import random

from .base import Scheduler
from .instance import Instance
from .search_utils import evaluate, initial_solution, propose


class TabuSearch(Scheduler):
    name = "Tabu"

    def __init__(self, iterations: int = 2000, neighbors: int = 10, tenure: int | None = 3,
                 p_swap: float = 0.25, p_insert: float = 0.25, seed: int = 0):
        self.iterations, self.neighbors, self.tenure = iterations, neighbors, tenure
        self.p_swap, self.p_insert, self.seed = p_swap, p_insert, seed
        self.trace = None      # set to a list to record (evaluations, best makespan) at each improvement

    def describe(self) -> str:
        return (f"evaluations={self.iterations}, neighbors={self.neighbors}, "
                f"tenure={'auto' if self.tenure is None else self.tenure}, "
                f"moves(swap/insert/critical)={self.p_swap}/{self.p_insert}/"
                f"{1 - self.p_swap - self.p_insert:.2f}, seed={self.seed}")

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

        base_tenure = self.tenure if self.tenure is not None else max(2, min(10, n // 5))
        tabu_until: dict[int, int] = {}          # job -> last iteration it is still tabu
        evaluations, iteration = 0, 0

        while evaluations < self.iterations:
            iteration += 1
            chosen = None                        # (cost, order, last, moved, machines, starts, eval index)
            for _ in range(min(self.neighbors, self.iterations - evaluations)):
                cand, moved = propose(cur_order, cur_last, rng, self.p_swap, self.p_insert)
                cost, last, machines, starts = evaluate(inst, cand)
                evaluations += 1

                is_tabu = any(tabu_until.get(job, 0) >= iteration for job in moved)
                if is_tabu and cost >= best_cost:            # aspiration criterion
                    continue
                if chosen is None or cost < chosen[0]:
                    chosen = (cost, cand, last, moved, machines, starts, evaluations)

            if chosen is None:                   # every sampled move was tabu
                continue

            cur_cost, cur_order, cur_last, moved, machines, starts, found_at = chosen
            tenure = base_tenure + rng.randint(0, base_tenure // 2)
            for job in moved:
                tabu_until[job] = iteration + tenure

            if cur_cost < best_cost:
                best_cost, best_machines, best_starts = cur_cost, machines, starts
                if self.trace is not None:
                    self.trace.append((3 + found_at, cur_cost))
                if best_cost == lb:
                    break

        return best_machines, best_starts
