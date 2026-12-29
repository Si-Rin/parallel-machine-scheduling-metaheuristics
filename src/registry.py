"""Algorithm registry: one place to build any algorithm from its name."""
from __future__ import annotations

from .bb import BranchAndBound
from .ga import GeneticAlgorithm
from .greedy import GreedyScheduler
from .lpt import LPTScheduler
from .sa import SimulatedAnnealing
from .spt import SPTScheduler
from .tabu import TabuSearch

ALGORITHMS = ["greedy", "spt", "lpt", "sa", "tabu", "ga", "bb"]      # one entry per algorithm
METAHEURISTICS = ["sa", "tabu", "ga"]


def make_algo(name: str, *, iterations: int = 2000, seed: int = 0, neighbors: int = 10,
              tenure: int | None = 3, population: int = 30, mutation: float = 0.7, time_limit: float = 30.0):
    if name == "greedy":
        return GreedyScheduler()
    if name == "spt":
        return SPTScheduler()
    if name == "lpt":
        return LPTScheduler()
    if name == "sa":
        return SimulatedAnnealing(iterations=iterations, seed=seed)
    if name == "tabu":
        return TabuSearch(iterations=iterations, neighbors=neighbors, tenure=tenure, seed=seed)
    if name == "ga":
        return GeneticAlgorithm(iterations=iterations, population=population, mutation_rate=mutation, seed=seed)
    if name == "bb":
        return BranchAndBound(time_limit=time_limit, seed=seed)
    raise ValueError(name)
