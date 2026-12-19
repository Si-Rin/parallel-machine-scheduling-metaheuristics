import warnings

from src.base import validate
from src.greedy import GreedyScheduler
from src.instance import Instance, load_instances
from src.spt import SPTScheduler


def make(durations, molds, unavailability=()):
    return Instance(len(durations), max(molds), 1, 1, tuple(durations), tuple(molds), tuple(unavailability))


def test_hand_computed_example():
    # p = 4 1 3 2, molds = 1 2 1 2 -> SPT order: j1, j3, j2, j0
    # j1 M0 [0,1) | j2 M1 [0,3) (j3 needs mold 2, busy until 1) | j3 M0 [1,3) | j0 M0 [3,7)
    inst = make([4, 1, 3, 2], [1, 2, 1, 2])
    sol = SPTScheduler().solve(inst)
    assert sol.machines == (0, 0, 1, 0)
    assert sol.starts == (3, 0, 0, 1)
    assert sol.makespan == 7 == inst.lower_bound
    validate(inst, sol)


def test_same_as_greedy_when_input_is_already_sorted():
    inst = make([1, 2, 3, 4, 5], [1, 2, 3, 1, 2])
    assert SPTScheduler().solve(inst).starts == GreedyScheduler().solve(inst).starts


def test_with_unavailability():
    inst = make([2, 5, 2, 5], [1, 1, 2, 2], [3, 1])
    sol = SPTScheduler().solve(inst)
    validate(inst, sol)


def test_valid_on_real_data():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for path in ("data/instances_A.txt", "data/instances_B.txt"):
            for inst in load_instances(path)[::20]:
                validate(inst, SPTScheduler().solve(inst))


def test_deterministic():
    inst = make([7, 1, 4, 9, 2, 2], [1, 2, 1, 2, 3, 3])
    first, second = SPTScheduler().solve(inst), SPTScheduler().solve(inst)
    assert (first.machines, first.starts) == (second.machines, second.starts)
