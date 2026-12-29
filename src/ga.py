"""Genetic Algorithm over priority lists.

Representation : a permutation of the jobs, decoded by ``src.decoder.list_schedule``
                 (the same as SA and Tabu, so the three can be compared fairly).
Initial pop.   : the Greedy / SPT / LPT orders, perturbed copies of the best of
                 them (so the population starts with good, different solutions)
                 and random permutations (diversity).
Selection      : tournament of size ``tournament``.
Crossover      : Order Crossover (OX): a slice of parent 1 is kept in place, the
                 other jobs follow the order of parent 2 - it preserves relative
                 order, which is what a priority list means.
Mutation       : a random swap or insertion (with probability ``mutation_rate``).
Replacement    : generational with elitism (the ``elite`` best survive).
Budget         : ``iterations`` evaluations in total, population included - the
                 same budget as SA and Tabu.
Stopping       : budget exhausted, or makespan == lower bound (proven optimum).
Seeding        : one RNG per instance from (seed, instance key): reproducible.
"""
from __future__ import annotations

import random

from .base import Scheduler
from .instance import Instance
from .search_utils import constructive_orders, evaluate, propose


def order_crossover(p1: list[int], p2: list[int], rng: random.Random) -> list[int]:
    """OX: keep p1[i:j] in place, fill the other positions with the missing jobs
    in the order they appear in p2 (starting after the slice, wrapping around)."""
    n = len(p1)
    i = rng.randrange(n)
    j = rng.randrange(i + 1, n + 1)
    kept = set(p1[i:j])
    child = [None] * n
    child[i:j] = p1[i:j]
    fill = [job for job in p2[j:] + p2[:j] if job not in kept]
    positions = list(range(j, n)) + list(range(0, i))
    for pos, job in zip(positions, fill):
        child[pos] = job
    return child


class GeneticAlgorithm(Scheduler):
    name = "GA"

    def __init__(self, iterations: int = 2000, population: int = 30, tournament: int = 3,
                 crossover_rate: float = 0.9, mutation_rate: float = 0.7, elite: int = 2,
                 seed: int = 0):
        self.iterations, self.population, self.tournament = iterations, population, tournament
        self.crossover_rate, self.mutation_rate, self.elite, self.seed = crossover_rate, mutation_rate, elite, seed
        self.trace = None      # set to a list to record (evaluations, best makespan) at each improvement

    def describe(self) -> str:
        return (f"evaluations={self.iterations}, population={self.population}, "
                f"tournament={self.tournament}, crossover={self.crossover_rate}, "
                f"mutation={self.mutation_rate}, elite={self.elite}, seed={self.seed}")

    def _schedule(self, inst: Instance):
        n, lb = inst.nb_tasks, inst.lower_bound
        rng = random.Random(f"{self.seed}-{inst.key}")
        evaluations = 0

        def make(order):
            nonlocal evaluations
            evaluations += 1
            cost, last, machines, starts = evaluate(inst, order)
            return (cost, order, last, machines, starts)

        # --- initial population (counts against the budget) ---
        pop = [make(order) for order in constructive_orders(inst)]
        best = min(pop, key=lambda ind: ind[0])         # min keeps the first: LPT wins ties
        if self.trace is not None:
            self.trace.append((evaluations, best[0]))   # evaluations == 3: the constructive start
        if best[0] == lb or n < 2:
            return best[3], best[4]

        size = max(self.population, len(pop) + 1)
        perturbed = (size - len(pop)) // 2
        while len(pop) < size and evaluations < self.iterations:
            if len(pop) - 3 < perturbed:                # best heuristic + a few random moves
                order = best[1]
                for _ in range(rng.randint(1, max(1, n // 10))):
                    order, _ = propose(order, best[2], rng, 0.5, 0.5)
            else:                                       # random permutation
                order = list(range(n))
                rng.shuffle(order)
            pop.append(make(order))
            if pop[-1][0] < best[0]:
                best = pop[-1]
                if self.trace is not None:
                    self.trace.append((evaluations, best[0]))
                if best[0] == lb:
                    return best[3], best[4]

        def select():
            return min(rng.sample(pop, min(self.tournament, len(pop))), key=lambda ind: ind[0])

        # --- generations ---
        while evaluations < self.iterations:
            pop.sort(key=lambda ind: ind[0])
            new_pop = pop[:self.elite]
            while len(new_pop) < size and evaluations < self.iterations:
                p1, p2 = select(), select()
                if rng.random() < self.crossover_rate:
                    child = order_crossover(p1[1], p2[1], rng)
                else:
                    child = p1[1][:]
                if rng.random() < self.mutation_rate:
                    child, _ = propose(child, 0, rng, 0.5, 0.5)    # swap or insertion only
                ind = make(child)
                new_pop.append(ind)
                if ind[0] < best[0]:
                    best = ind
                    if self.trace is not None:
                        self.trace.append((evaluations, best[0]))
                    if best[0] == lb:
                        return best[3], best[4]
            pop = new_pop

        return best[3], best[4]
