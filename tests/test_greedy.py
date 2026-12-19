import csv
import warnings

import pytest

from src.base import build_solution, validate
from src.decoder import list_schedule
from src.greedy import GreedyScheduler
from src.instance import Instance, load_instances


def make(durations, molds, unavailability=()):
    return Instance(len(durations), max(molds), 1, 1, tuple(durations), tuple(molds), tuple(unavailability))


def test_hand_computed_example():
    # p = 3 3 2 2 2, molds = 1 2 1 2 3
    # j0 M0 [0,3) | j1 M1 [0,3) | j2 M0 [3,5) | j3 M1 [3,5) | j4 M0 [5,7)
    inst = make([3, 3, 2, 2, 2], [1, 2, 1, 2, 3])
    sol = GreedyScheduler().solve(inst)
    assert sol.machines == (0, 1, 0, 1, 0)
    assert sol.starts == (0, 0, 3, 3, 5)
    assert sol.makespan == 7
    validate(inst, sol)


def test_skips_a_job_blocked_by_the_other_machine():
    # j1 has the same mold as j0, so M1 starts j2 at time 0 instead
    inst = make([2, 2, 2], [1, 1, 2])
    sol = GreedyScheduler().solve(inst)
    assert sol.machines == (0, 1, 0) or sol.starts[2] == 0
    assert sol.starts[2] == 0 and sol.machines[2] == 1
    assert sol.makespan == 4
    validate(inst, sol)


def test_single_mold_forces_a_sequence():
    inst = make([3, 4, 5], [1, 1, 1])
    sol = GreedyScheduler().solve(inst)
    assert sol.makespan == 12 == inst.lower_bound   # nothing can overlap
    validate(inst, sol)


def test_validate_rejects_mold_overlap():
    inst = make([3, 3], [1, 1])
    bad = build_solution(inst, (0, 1), (0, 0))      # same mold on both machines at once
    with pytest.raises(AssertionError, match="mold"):
        validate(inst, bad)


def test_validate_rejects_machine_overlap():
    inst = make([3, 3], [1, 2])
    bad = build_solution(inst, (0, 0), (0, 1))
    with pytest.raises(AssertionError, match="machine"):
        validate(inst, bad)


def test_lower_bound_uses_heaviest_mold():
    inst = make([5, 5, 1, 1], [1, 1, 2, 2])   # sum/2 = 6, but mold 1 alone needs 10
    assert inst.basic_bound == 6 and inst.lower_bound == 10


def test_decoder_accepts_any_permutation():
    inst = make([4, 1, 3, 2], [1, 2, 1, 2])
    machines, starts = list_schedule(inst, [2, 0, 3, 1])
    validate(inst, build_solution(inst, machines, starts))
    with pytest.raises(AssertionError):
        list_schedule(inst, [0, 0, 1, 2])


def test_valid_on_real_data_A():
    for inst in load_instances("data/instances_A.txt", "data/bounds_BB_A.txt")[::7]:
        sol = GreedyScheduler().solve(inst)
        validate(inst, sol)
        assert inst.file_bound <= inst.lower_bound   # the file's bound is a (weaker) valid bound


def test_makespans_identical_to_previous_results_on_A():
    """The decoder extended for instances B must reproduce the verified A results."""
    with open("tests/data/greedy_A_reference.csv", encoding="utf-8") as f:
        reference = {(int(r["n"]), int(r["molds"]), int(r["class"]), int(r["instance"])): int(r["makespan"])
                     for r in csv.DictReader(f)}
    instances = load_instances("data/instances_A.txt")
    assert len(instances) == len(reference) == 2100
    for inst in instances:
        assert GreedyScheduler().solve(inst).makespan == reference[inst.key]


def test_makespans_identical_to_previous_results_on_B():
    with open("tests/data/greedy_B_reference.csv", encoding="utf-8") as f:
        reference = {(int(r["n"]), int(r["molds"]), int(r["class"]), int(r["instance"])): int(r["makespan"])
                     for r in csv.DictReader(f)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        instances = load_instances("data/instances_B.txt")
    assert len(instances) == len(reference) == 1860
    for inst in instances:
        assert GreedyScheduler().solve(inst).makespan == reference[inst.key]


# ---------- instances B: unavailability after each use of a mold ----------

def test_unavailability_delays_the_next_use_of_the_mold():
    # same mold, u = 2: j0 [0,3), then j1 cannot start before 3 + 2 = 5
    inst = make([3, 3], [1, 1], [2])
    sol = GreedyScheduler().solve(inst)
    assert sol.starts == (0, 5) and sol.makespan == 8 == inst.lower_bound
    validate(inst, sol)


def test_unavailability_used_to_run_other_molds_meanwhile():
    # mold 1 is unavailable for 10 after each use; mold 2 jobs fill the gap
    inst = make([2, 2, 3, 3], [1, 1, 2, 2], [10, 0])
    sol = GreedyScheduler().solve(inst)
    validate(inst, sol)
    assert sol.makespan == 14 == inst.lower_bound     # 2 + 10 + 2


def test_validate_rejects_gap_too_small():
    inst = make([3, 3], [1, 1], [2])
    bad = build_solution(inst, (0, 1), (0, 4))        # gap of 1 < u = 2
    with pytest.raises(AssertionError, match="gap"):
        validate(inst, bad)


def test_mold_bound_with_unavailability():
    inst = make([1, 1, 1, 1, 1], [1, 1, 1, 2, 2], [4, 0])   # 3 uses of mold 1: 3 + 2*4 = 11
    assert inst.mold_bound == 11 and inst.lower_bound == 11


def test_loader_detects_type_B_and_warns_on_count_mismatch():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        instances = load_instances("data/instances_B.txt")
    assert len(instances) == 1860                       # header says 2280: all M=5 instances are missing
    assert any("announces 2280" in str(w.message) for w in caught)
    first = instances[0]
    assert first.key == (15, 2, 1, 1) and first.unavailability == (5, 2)


def test_valid_on_real_data_B():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        instances = load_instances("data/instances_B.txt")
    for inst in instances[::25]:
        validate(inst, GreedyScheduler().solve(inst))
