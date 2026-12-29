"""Branch and Bound checked against an independent exact method: a big-M MILP
(solved by SciPy/HiGHS) that shares no code or reasoning with the B&B."""
import itertools
import random
import warnings

import numpy as np
import pytest
from scipy.optimize import Bounds, LinearConstraint, milp

from src.base import validate
from src.bb import BranchAndBound
from src.instance import Instance, load_instances


def make(durations, molds, unavailability=()):
    return Instance(len(durations), max(molds), 1, 1, tuple(durations), tuple(molds), tuple(unavailability))


def milp_optimum(inst: Instance, presolve: bool = False, time_limit: float | None = None) -> int:
    """Optimal makespan by MILP. Variables: starts s_j, machine y_j, order z_ij (i<j), makespan C."""
    n, d = inst.nb_tasks, inst.durations
    H = sum(d) + sum(inst.gap(k) * c for k, c in {k: inst.molds.count(k) for k in set(inst.molds)}.items()) + 1
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    zi = {p: 2 * n + t for t, p in enumerate(pairs)}
    nv = 2 * n + len(pairs) + 1
    C = nv - 1
    rows, lows = [], []

    def add(coefs, low):                                   # sum(coef * var) >= low
        row = np.zeros(nv)
        for v, c in coefs:
            row[v] += c
        rows.append(row), lows.append(low)

    for j in range(n):
        add([(C, 1), (j, -1)], d[j])                       # C >= s_j + d_j
    for (i, j) in pairs:
        z = zi[(i, j)]
        if inst.molds[i] == inst.molds[j]:
            g = inst.gap(inst.molds[i])
            add([(j, 1), (i, -1), (z, -H)], d[i] + g - H)  # i before j
            add([(i, 1), (j, -1), (z, H)], d[j] + g)       # j before i
        else:                                              # disjunction only if on the same machine
            yi, yj = n + i, n + j
            add([(j, 1), (i, -1), (z, -H), (yi, H), (yj, H)], d[i] - H)               # i<j, machine 0
            add([(j, 1), (i, -1), (z, -H), (yi, -H), (yj, -H)], d[i] - H - 2 * H)     # i<j, machine 1
            add([(i, 1), (j, -1), (z, H), (yi, H), (yj, H)], d[j])                    # j<i, machine 0
            add([(i, 1), (j, -1), (z, H), (yi, -H), (yj, -H)], d[j] - 2 * H)          # j<i, machine 1
    cost = np.zeros(nv)
    cost[C] = 1
    integrality = np.zeros(nv)
    integrality[n:2 * n + len(pairs)] = 1
    lower = np.zeros(nv)
    upper = np.full(nv, H, dtype=float)
    upper[n:2 * n + len(pairs)] = 1
    res = milp(cost, constraints=LinearConstraint(np.array(rows), np.array(lows), np.inf),
               integrality=integrality, bounds=Bounds(lower, upper),
               options={"presolve": presolve, **({"time_limit": time_limit} if time_limit else {})})   # presolve off by default: it fails on some of these big-M models
    assert res.success, res.message
    optimum = round(res.fun)
    assert inst.lower_bound <= optimum <= H           # sanity: the oracle itself must respect the bounds
    return optimum


def brute_force_optimum(inst: Instance) -> int:
    """Second oracle: try every job order and every machine assignment (no reductions, no bounds);
    each job starts as early as its machine and its mold allow. Only for tiny instances."""
    n, d, molds = inst.nb_tasks, inst.durations, inst.molds
    gap = {k: inst.gap(k) for k in set(molds)}
    best = float("inf")
    for perm in itertools.permutations(range(n)):
        for mask in range(2 ** (n - 1)):                    # first job of the order on machine 0 (symmetry)
            free, ready = [0, 0], {k: 0 for k in gap}
            for pos, job in enumerate(perm):
                m = 0 if pos == 0 else (mask >> (pos - 1)) & 1
                start = max(free[m], ready[molds[job]])
                free[m] = start + d[job]
                ready[molds[job]] = free[m] + gap[molds[job]]
            best = min(best, max(free))
    return best


def oracle_optimum(inst: Instance) -> int:
    try:
        return milp_optimum(inst)
    except AssertionError:                                  # HiGHS sometimes fails internally on big-M models
        return brute_force_optimum(inst)


def random_instance(rng, n, molds, max_d, max_gap):
    return make([rng.randint(1, max_d) for _ in range(n)], [rng.randint(1, molds) for _ in range(n)],
                [rng.randint(0, max_gap) for _ in range(molds)])


def test_milp_oracle_on_hand_cases():
    assert milp_optimum(make([3, 3], [1, 1], [2])) == 8            # same mold: 3 + 2 + 3
    assert milp_optimum(make([3, 3], [1, 2])) == 3                 # two machines, no conflict
    assert milp_optimum(make([4, 1, 3, 2], [1, 2, 1, 2])) == 7     # mold 1 forces 4 + 3


def test_the_two_oracles_agree():
    rng = random.Random(7)
    agreed = 0
    for _ in range(15):
        inst = random_instance(rng, n=rng.randint(3, 6), molds=rng.randint(1, 3), max_d=6, max_gap=4)
        try:
            exact = milp_optimum(inst)
        except AssertionError:
            continue
        assert exact == brute_force_optimum(inst), inst
        agreed += 1
    assert agreed >= 10


@pytest.mark.parametrize("warm", ["heuristic", "ga", "portfolio"])
def test_matches_the_oracles_on_random_small_instances(warm):
    rng = random.Random(2024)
    for _ in range(40):
        inst = random_instance(rng, n=rng.randint(3, 7), molds=rng.randint(1, 4),
                               max_d=rng.choice([3, 6, 9]), max_gap=rng.choice([0, 2, 5]))
        sol = BranchAndBound(time_limit=20, warm_start=warm, warm_iterations=50).solve(inst)
        validate(inst, sol)
        info = dict(sol.extra)
        assert info["optimal"] is True
        assert sol.makespan == oracle_optimum(inst), (inst, sol.makespan)


def test_improves_a_bad_incumbent_and_reports_statistics():
    # the heuristics are not optimal here; the exact search must find the optimum
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inst = {i.key: i for i in load_instances("data/instances_B.txt")}[(15, 10, 1, 2)]
    sol = BranchAndBound(time_limit=30, warm_start="heuristic").solve(inst)
    info = dict(sol.extra)
    assert info["initial_ub"] == 42 and sol.makespan == 40 == inst.lower_bound
    assert info["optimal"] and info["nodes"] > 0
    validate(inst, sol)


def test_stops_at_the_time_limit_and_never_worsens_the_incumbent():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inst = {i.key: i for i in load_instances("data/instances_B.txt")}[(60, 10, 4, 2)]
    sol = BranchAndBound(time_limit=0.3, warm_start="heuristic").solve(inst)
    info = dict(sol.extra)
    validate(inst, sol)
    assert sol.makespan <= info["initial_ub"]
    assert info["final_lb"] == inst.lower_bound          # only the root bound is claimed after a timeout
    assert sol.elapsed < 3


def test_trivial_instances_need_no_search():
    inst = make([5], [1])
    sol = BranchAndBound().solve(inst)
    assert sol.makespan == 5 and dict(sol.extra)["optimal"] and dict(sol.extra)["nodes"] == 0
