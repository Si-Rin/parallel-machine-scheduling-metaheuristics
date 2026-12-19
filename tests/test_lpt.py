import warnings

from src.base import validate
from src.instance import Instance, load_instances
from src.lpt import LPTScheduler
from src.spt import SPTScheduler


def make(durations, molds, unavailability=()):
    return Instance(len(durations), max(molds), 1, 1, tuple(durations), tuple(molds), tuple(unavailability))


def test_hand_computed_example():
    # p = 4 1 3 2, molds = 1 2 1 2 -> LPT order: j0, j2, j3, j1
    # j0 M0 [0,4) | j3 M1 [0,2) (j2 shares mold 1 with j0) | j1 M1 [2,3) | j2 M1 [4,7)
    inst = make([4, 1, 3, 2], [1, 2, 1, 2])
    sol = LPTScheduler().solve(inst)
    assert sol.machines == (0, 1, 1, 1)
    assert sol.starts == (0, 2, 4, 0)
    assert sol.makespan == 7 == inst.lower_bound
    validate(inst, sol)


def test_ties_keep_input_order():
    inst = make([5, 5, 5, 5], [1, 2, 3, 4])
    assert LPTScheduler().solve(inst).starts == (0, 0, 5, 5)


def test_classic_lpt_beats_spt_without_conflicts():
    # all molds distinct = plain P2||Cmax: 3 3 2 2 2 -> LPT 7 (optimal), SPT 7 too; 7 6 5 4 4 3 -> LPT optimal
    inst = make([7, 6, 5, 4, 4, 3], [1, 2, 3, 4, 5, 6])
    assert LPTScheduler().solve(inst).makespan == 15     # 29 total -> 15 is optimal
    assert LPTScheduler().solve(inst).makespan <= SPTScheduler().solve(inst).makespan


def test_with_unavailability():
    inst = make([2, 5, 2, 5], [1, 1, 2, 2], [3, 1])
    validate(inst, LPTScheduler().solve(inst))


def test_valid_on_real_data():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for path in ("data/instances_A.txt", "data/instances_B.txt"):
            for inst in load_instances(path)[::20]:
                validate(inst, LPTScheduler().solve(inst))


def test_deterministic():
    inst = make([7, 1, 4, 9, 2, 2], [1, 2, 1, 2, 3, 3])
    first, second = LPTScheduler().solve(inst), LPTScheduler().solve(inst)
    assert (first.machines, first.starts) == (second.machines, second.starts)
