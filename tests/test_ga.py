import random
import warnings

from src.base import validate
from src.ga import GeneticAlgorithm, order_crossover
from src.greedy import GreedyScheduler
from src.instance import Instance, load_instances
from src.lpt import LPTScheduler
from src.spt import SPTScheduler


def make(durations, molds, unavailability=()):
    return Instance(len(durations), max(molds), 1, 1, tuple(durations), tuple(molds), tuple(unavailability))


def best_heuristic(inst):
    return min(a().solve(inst).makespan for a in (GreedyScheduler, SPTScheduler, LPTScheduler))


def test_order_crossover_gives_valid_permutations_that_keep_a_slice():
    rng = random.Random(1)
    for n in (2, 3, 7, 40):
        for _ in range(200):
            p1, p2 = list(range(n)), list(range(n))
            rng.shuffle(p1), rng.shuffle(p2)
            child = order_crossover(p1, p2, rng)
            assert sorted(child) == list(range(n))
            # some contiguous slice of p1 is kept at the same positions
            assert any(child[k] == p1[k] for k in range(n))


def test_order_crossover_hand_example():
    class Fixed(random.Random):
        values = iter([2, 5])                    # slice p1[2:5]
        def randrange(self, *args):
            return next(self.values)
    p1, p2 = [0, 1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1, 0]
    child = order_crossover(p1, p2, Fixed())
    assert child[2:5] == [2, 3, 4]               # kept from p1
    # p2 read from position 5 (just after the slice), wrapping: 1 0 6 5 4 3 2 -> without 2,3,4: 1 0 6 5
    # written from position 5 on, wrapping to the start: positions 5,6,0,1
    assert child == [6, 5, 2, 3, 4, 1, 0]


def test_improves_on_a_real_instance_and_is_feasible():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        B = {i.key: i for i in load_instances("data/instances_B.txt")}
    inst = B[(15, 10, 1, 2)]                      # best heuristic 42, optimum 40
    sol = GeneticAlgorithm(seed=0).solve(inst)
    validate(inst, sol)
    assert best_heuristic(inst) > sol.makespan


def test_never_worse_than_the_constructive_heuristics():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        instances = load_instances("data/instances_A.txt")[::97] + load_instances("data/instances_B.txt")[::83]
    for inst in instances:
        sol = GeneticAlgorithm(iterations=200).solve(inst)
        validate(inst, sol)
        assert sol.makespan <= best_heuristic(inst)


def test_respects_the_evaluation_budget():
    import src.ga as ga_module
    calls = []
    original = ga_module.evaluate
    ga_module.evaluate = lambda *a, **k: (calls.append(1), original(*a, **k))[1]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            inst = {i.key: i for i in load_instances("data/instances_B.txt")}[(60, 10, 3, 10)]   # not solved to the bound
        GeneticAlgorithm(iterations=137).solve(inst)
    finally:
        ga_module.evaluate = original
    assert len(calls) <= 137


def test_reproducible_with_same_seed():
    inst = make([6, 5, 5, 4, 4, 3, 3, 2], [1, 1, 2, 2, 3, 3, 1, 2], [3, 2, 4])
    a, b = GeneticAlgorithm(iterations=300, seed=5).solve(inst), GeneticAlgorithm(iterations=300, seed=5).solve(inst)
    assert (a.machines, a.starts) == (b.machines, b.starts)


def test_tiny_instances():
    assert GeneticAlgorithm().solve(make([5], [1])).makespan == 5
    two = make([5, 3], [1, 1], [2])
    sol = GeneticAlgorithm().solve(two)
    validate(two, sol)
    assert sol.makespan == 10
    three = make([4, 4, 4], [1, 2, 3])                  # population larger than the number of orders
    validate(three, GeneticAlgorithm(population=50).solve(three))
