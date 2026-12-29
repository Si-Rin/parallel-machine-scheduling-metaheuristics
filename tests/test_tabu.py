import warnings

from src.base import validate
from src.greedy import GreedyScheduler
from src.instance import Instance, load_instances
from src.lpt import LPTScheduler
from src.spt import SPTScheduler
from src.tabu import TabuSearch


def make(durations, molds, unavailability=()):
    return Instance(len(durations), max(molds), 1, 1, tuple(durations), tuple(molds), tuple(unavailability))


def best_heuristic(inst):
    return min(a().solve(inst).makespan for a in (GreedyScheduler, SPTScheduler, LPTScheduler))


def test_improves_on_a_real_instance_and_is_feasible():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        B = {i.key: i for i in load_instances("data/instances_B.txt")}
    inst = B[(15, 10, 1, 2)]                       # best heuristic 42, optimum 40
    sol = TabuSearch(seed=0).solve(inst)
    validate(inst, sol)
    assert best_heuristic(inst) > sol.makespan


def test_never_worse_than_the_constructive_heuristics():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        instances = load_instances("data/instances_A.txt")[::97] + load_instances("data/instances_B.txt")[::83]
    for inst in instances:
        sol = TabuSearch(iterations=200).solve(inst)
        validate(inst, sol)
        assert sol.makespan <= best_heuristic(inst)


def test_respects_the_evaluation_budget():
    import src.tabu as tabu_module
    calls = []
    original = tabu_module.evaluate
    tabu_module.evaluate = lambda *a, **k: (calls.append(1), original(*a, **k))[1]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            inst = {i.key: i for i in load_instances("data/instances_B.txt")}[(60, 10, 3, 10)]   # not solved to the bound
        TabuSearch(iterations=137, neighbors=10).solve(inst)
    finally:
        tabu_module.evaluate = original
    assert len(calls) <= 137


def test_reproducible_with_same_seed():
    inst = make([6, 5, 5, 4, 4, 3, 3, 2], [1, 1, 2, 2, 3, 3, 1, 2], [3, 2, 4])
    a, b = TabuSearch(iterations=300, seed=5).solve(inst), TabuSearch(iterations=300, seed=5).solve(inst)
    assert (a.machines, a.starts) == (b.machines, b.starts)


def test_tiny_instances_and_auto_tenure():
    assert TabuSearch().solve(make([5], [1])).makespan == 5
    two = make([5, 3], [1, 1], [2])
    sol = TabuSearch(tenure=None).solve(two)
    validate(two, sol)
    assert sol.makespan == 10
