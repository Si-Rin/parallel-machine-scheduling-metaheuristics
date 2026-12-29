"""Exact method: Branch and Bound for P2 | mold, unavailability | Cmax.

Search space
    A schedule is built job by job. A node is a partial schedule; a branch places
    one more job on one of the two machines at the earliest time allowed by
    (a) the machine (free time) and (b) its mold (end of the last use + gap).
    Every semi-active schedule - and so an optimal one - can be built this way,
    when jobs are placed by non-decreasing start time.

Reductions (they remove duplicates, they never remove all optimal schedules)
    * canonical order: start times never decrease along a branch (ties: by job class);
    * identical jobs (same duration and mold) are interchangeable: only one is tried;
    * machines are identical: with equal free times only one machine is tried, and
      when a job would start at the same time on both, the machine that was
      free later is used (it keeps the earlier-free machine available).

Lower bound at a node (a valid lower bound on every completion of the node)
    * the load bound  ceil((free_1 + free_2 + remaining work) / 2);
    * the machine bound  max(free_1, free_2);
    * the longest remaining job starts no earlier than the first free machine;
    * the mold chain bound: the remaining jobs of a mold run one after the other,
      with a gap u_k between two uses.

Upper bound at the root (warm start; the assignment suggests using a heuristic
solution to help the exact method): ``"heuristic"`` = best of Greedy/SPT/LPT;
``"ga"`` = a short Genetic Algorithm run; ``"portfolio"`` (default) = the GA, and
only if it does not reach the lower bound, also Simulated Annealing and Tabu Search,
keeping the best of the three. Reaching the lower bound proves optimality at once. The search is depth first;
it stops at the lower bound, when the tree is exhausted (the incumbent is then
proved optimal) or when ``time_limit`` seconds / ``node_limit`` nodes are used.
"""
from __future__ import annotations

import sys
from time import perf_counter

from .base import Scheduler
from .ga import GeneticAlgorithm
from .instance import Instance
from .sa import SimulatedAnnealing
from .search_utils import initial_solution
from .tabu import TabuSearch


class BranchAndBound(Scheduler):
    name = "B&B"

    def __init__(self, time_limit: float = 30.0, node_limit: int | None = None,
                 warm_start: str = "portfolio", warm_iterations: int = 2000, seed: int = 0):
        assert warm_start in ("portfolio", "ga", "heuristic")
        self.time_limit, self.node_limit = time_limit, node_limit
        self.warm_start, self.warm_iterations, self.seed = warm_start, warm_iterations, seed
        self.info: dict = {}

    def describe(self) -> str:
        return (f"time_limit={self.time_limit}s, warm_start={self.warm_start}"
                f"({self.warm_iterations} evaluations), seed={self.seed}")

    # ------------------------------------------------------------------
    def _schedule(self, inst: Instance):
        started = perf_counter()
        n, root_lb = inst.nb_tasks, inst.lower_bound

        # ---- upper bound (incumbent) ----
        if self.warm_start in ("ga", "portfolio"):
            warm = GeneticAlgorithm(iterations=self.warm_iterations, seed=self.seed).solve(inst)
            best_machines, best_starts, ub = warm.machines, warm.starts, warm.makespan
            if self.warm_start == "portfolio" and ub > root_lb:
                for other in (SimulatedAnnealing(iterations=self.warm_iterations, seed=self.seed),
                              TabuSearch(iterations=self.warm_iterations, seed=self.seed)):
                    if ub == root_lb:
                        break
                    candidate = other.solve(inst)
                    if candidate.makespan < ub:
                        best_machines, best_starts, ub = candidate.machines, candidate.starts, candidate.makespan
        else:
            cost, _, best_machines, best_starts, _ = initial_solution(inst)
            ub = cost
        stats = {"nodes": 0, "optimal": ub == root_lb, "root_lb": root_lb, "final_lb": root_lb, "initial_ub": ub}
        if ub == root_lb or n < 2:
            stats["optimal"], stats["final_lb"] = True, ub
            self.info = stats
            return best_machines, best_starts

        # ---- data: classes of identical jobs, longest first ----
        d, mold, gaps, nb_molds = inst.durations, inst.molds, inst.unavailability, inst.nb_molds
        gap = [0] * (nb_molds + 1)
        for k in range(1, nb_molds + 1):
            gap[k] = inst.gap(k)
        groups: dict[tuple[int, int], list[int]] = {}
        for j in range(n):
            groups.setdefault((d[j], mold[j]), []).append(j)
        keys = sorted(groups, key=lambda key: (-key[0], key[1]))
        c_dur = [key[0] for key in keys]
        c_mold = [key[1] for key in keys]
        c_jobs = [groups[key] for key in keys]
        c_left = [len(jobs) for jobs in c_jobs]            # jobs of the class not placed yet
        n_classes = len(keys)

        m_load = [0] * (nb_molds + 1)                      # remaining work / count per mold
        m_cnt = [0] * (nb_molds + 1)
        for j in range(n):
            m_load[mold[j]] += d[j]
            m_cnt[mold[j]] += 1
        molds_present = [k for k in range(1, nb_molds + 1) if m_cnt[k]]

        free = [0, 0]
        ready = [0] * (nb_molds + 1)
        remaining = [inst.total_duration]
        machine_of, start_of = [0] * n, [0] * n
        incumbent = [ub, best_machines, best_starts]
        state = {"nodes": 0, "stop": False}
        deadline = started + self.time_limit
        node_limit = self.node_limit if self.node_limit is not None else float("inf")

        def search(depth: int, last_start: int, last_cls: int) -> None:
            state["nodes"] += 1
            if (state["nodes"] & 255) == 0 and (perf_counter() > deadline or state["nodes"] > node_limit):
                state["stop"] = True
            if state["stop"]:
                return
            if depth == n:
                cmax = free[0] if free[0] > free[1] else free[1]
                if cmax < incumbent[0]:
                    incumbent[0], incumbent[1], incumbent[2] = cmax, tuple(machine_of), tuple(start_of)
                return

            # ---- lower bound of the node ----
            e0 = free[0] if free[0] > last_start else last_start
            e1 = free[1] if free[1] > last_start else last_start
            fmin, fmax = (e0, e1) if e0 <= e1 else (e1, e0)
            lb = fmax
            load_lb = (e0 + e1 + remaining[0] + 1) // 2
            if load_lb > lb:
                lb = load_lb
            for c in range(n_classes):                      # classes are sorted by duration
                if c_left[c]:
                    if fmin + c_dur[c] > lb:
                        lb = fmin + c_dur[c]
                    break
            for k in molds_present:
                if m_cnt[k]:
                    r = ready[k] if ready[k] > fmin else fmin
                    chain = r + m_load[k] + (m_cnt[k] - 1) * gap[k]
                    if chain > lb:
                        lb = chain
            if lb >= incumbent[0]:
                return

            # ---- branching ----
            options = []
            same_free = free[0] == free[1]
            for c in range(n_classes):
                if not c_left[c]:
                    continue
                r = ready[c_mold[c]]
                s0 = free[0] if free[0] > r else r
                s1 = free[1] if free[1] > r else r
                if same_free:
                    cands = ((s0, 0),)
                elif s0 == s1:                              # same start: use the machine free later
                    cands = ((s0, 0),) if free[0] > free[1] else ((s1, 1),)
                else:
                    cands = ((s0, 0), (s1, 1))
                for s, m in cands:
                    if s < last_start or (s == last_start and c < last_cls):
                        continue                            # not in canonical order
                    options.append((s, c, m))
            options.sort()

            for s, c, m in options:
                job = c_jobs[c][len(c_jobs[c]) - c_left[c]]
                k, p = c_mold[c], c_dur[c]
                old_free, old_ready = free[m], ready[k]
                machine_of[job], start_of[job] = m, s
                free[m], ready[k] = s + p, s + p + gap[k]
                c_left[c] -= 1
                m_load[k] -= p
                m_cnt[k] -= 1
                remaining[0] -= p

                search(depth + 1, s, c)

                remaining[0] += p
                m_cnt[k] += 1
                m_load[k] += p
                c_left[c] += 1
                free[m], ready[k] = old_free, old_ready
                if state["stop"]:
                    return

        limit = sys.getrecursionlimit()
        sys.setrecursionlimit(max(limit, n + 1000))
        try:
            search(0, 0, 0)
        finally:
            sys.setrecursionlimit(limit)

        finished = not state["stop"]
        stats.update(nodes=state["nodes"], optimal=finished or incumbent[0] == root_lb,
                     final_lb=incumbent[0] if finished else root_lb)
        self.info = stats
        return incumbent[1], incumbent[2]
