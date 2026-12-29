import warnings

from src.base import validate
from src.greedy import GreedyScheduler
from src.instance import Instance, load_instances
from src.lpt import LPTScheduler
from src.sa import SimulatedAnnealing
from src.spt import SPTScheduler


def make(durations, molds, unavailability=()):
    return Instance(len(durations), max(molds), 1, 1, tuple(durations), tuple(molds), tuple(unavailability))


def load_B():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {i.key: i for i in load_instances("data/instances_B.txt")}


def best_heuristic(inst):
    return min(a().solve(inst).makespan for a in (GreedyScheduler, SPTScheduler, LPTScheduler))


def test_improves_on_a_real_instance_and_is_feasible():
    B = load_B()
    for key, expected in [((15, 10, 1, 2), 40), ((15, 10, 1, 3), 52), ((15, 10, 1, 4), 43)]:
        inst = B[key]
        sol = SimulatedAnnealing(seed=0).solve(inst)
        validate(inst, sol)
        assert best_heuristic(inst) > sol.makespan
        assert sol.makespan == expected == inst.lower_bound       # proven optimal (= lower bound)


def test_never_worse_than_the_constructive_heuristics():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        instances = load_instances("data/instances_A.txt")[::97] + load_instances("data/instances_B.txt")[::83]
    for inst in instances:
        sol = SimulatedAnnealing(iterations=200).solve(inst)
        validate(inst, sol)
        assert sol.makespan <= best_heuristic(inst)


def test_reproducible_with_same_seed():
    inst = load_B()[(30, 10, 1, 1)]
    a, b = SimulatedAnnealing(iterations=300, seed=5).solve(inst), SimulatedAnnealing(iterations=300, seed=5).solve(inst)
    assert (a.machines, a.starts) == (b.machines, b.starts)


def test_stops_immediately_when_a_heuristic_is_optimal():
    inst = make([4, 1, 3, 2], [1, 2, 1, 2])          # LPT already reaches the lower bound (7)
    sol = SimulatedAnnealing().solve(inst)
    assert sol.makespan == 7 == inst.lower_bound


def test_tiny_instances():
    one = make([5], [1])
    assert SimulatedAnnealing().solve(one).makespan == 5
    two = make([5, 3], [1, 1], [2])                  # same mold: 5 + 2 + 3
    sol = SimulatedAnnealing().solve(two)
    validate(two, sol)
    assert sol.makespan == 10


def test_results_unchanged_after_refactoring():
    """SA makespans must stay identical to the verified run (every 20th B instance)."""
    import csv
    with open("tests/data/sa_B_reference.csv", encoding="utf-8") as f:
        reference = {(int(r["n"]), int(r["molds"]), int(r["class"]), int(r["instance"])): int(r["makespan"])
                     for r in csv.DictReader(f)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        instances = load_instances("data/instances_B.txt")[::20]
    for inst in instances:
        assert SimulatedAnnealing().solve(inst).makespan == reference[inst.key]
