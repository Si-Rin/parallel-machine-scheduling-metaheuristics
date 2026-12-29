"""Run one algorithm on every instance of a benchmark and summarise the results.

Usage:  py run.py --algo lpt                          # instances A (default)
        py run.py --algo lpt --set B
        py run.py --algo sa --set B --workers 8       # use 8 processes
        py run.py --algo sa --compare greedy spt lpt  # compare with results/<algo>_<set>.csv
        py run.py --algo sa --stride 20               # quick test: every 20th instance only
        py run.py --algo tabu --neighbors 10 --tenure 3 --compare sa lpt
        py run.py --algo ga --population 30 --mutation 0.7 --compare sa tabu
        py run.py --algo sa --iterations 5000 --seed 1
        py run.py --algo lpt --set B --gantt 30,10,1,1
        (--instances / --bounds / --out override the defaults of the chosen set)
"""
from __future__ import annotations

import argparse
import csv
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

from src.base import validate
from src.instance import load_instances
from src.plot import plot_gantt
from src.registry import ALGORITHMS, make_algo

_ALGO = None


def _init_worker(name: str, params: dict) -> None:
    global _ALGO
    _ALGO = make_algo(name, **params)


def _solve(inst):
    return _ALGO.solve(inst)


def summarise(rows, label, keyfn):
    groups = defaultdict(list)
    for r in rows:
        groups[keyfn(r)].append(r)
    print(f"{'by ' + label:<12}{'#inst':>6}{'mean gap %':>12}{'max gap %':>11}{'= LB':>8}{'mean ms':>10}")
    for k in sorted(groups):
        g = groups[k]
        print(f"{k:<12}{len(g):>6}{mean(r['gap_pct'] for r in g):>12.3f}"
              f"{max(r['gap_pct'] for r in g):>11.3f}"
              f"{sum(r['reaches_lb'] for r in g):>8}{1000 * mean(r['time_s'] for r in g):>10.3f}")
    print()


def compare(rows, other: str, set_name: str) -> None:
    path = Path(f"results/{other}_{set_name}.csv")
    if not path.exists():
        print(f"(no {path}: run `python run.py --algo {other} --set {set_name}` first to compare)")
        return
    with open(path, encoding="utf-8") as f:
        ref = {(int(r["n"]), int(r["molds"]), int(r["class"]), int(r["instance"])): int(r["makespan"])
               for r in csv.DictReader(f)}
    diffs = [(r["makespan"], ref[k]) for r in rows
             if (k := (r["n"], r["molds"], r["class"], r["instance"])) in ref]
    better = sum(a < b for a, b in diffs)
    worse = sum(a > b for a, b in diffs)
    print(f"vs {other}: better on {better}, equal on {len(diffs) - better - worse}, worse on {worse} "
          f"of {len(diffs)} common instances | mean makespan difference "
          f"{mean(100 * (a - b) / b for a, b in diffs):+.3f}%")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=ALGORITHMS, required=True)
    ap.add_argument("--set", choices=["A", "B"], default="A")
    ap.add_argument("--instances", default=None)
    ap.add_argument("--bounds", default=None, help="B&B result file (set A only)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--compare", choices=ALGORITHMS, nargs="+", default=[])
    ap.add_argument("--gantt", default=None, help="n,molds,class,id of one instance to draw")
    ap.add_argument("--workers", type=int, default=1, help="number of processes")
    ap.add_argument("--stride", type=int, default=1, help="use every k-th instance only (quick tests)")
    ap.add_argument("--only", nargs="+", default=[], metavar="n,molds,class,id",
                    help="run only these instances, e.g. --only 60,10,6,9")
    ap.add_argument("--iterations", type=int, default=2000, help="evaluation budget (sa, tabu, ga)")
    ap.add_argument("--seed", type=int, default=0, help="random seed (sa, tabu, ga)")
    ap.add_argument("--neighbors", type=int, default=10, help="neighbours sampled per iteration (tabu)")
    ap.add_argument("--tenure", type=int, default=3, help="tabu tenure; 0 = adapt to the size (tabu)")
    ap.add_argument("--population", type=int, default=30, help="population size (ga)")
    ap.add_argument("--mutation", type=float, default=0.7, help="mutation probability per child (ga)")
    ap.add_argument("--time-limit", type=float, default=30.0, help="seconds per instance (bb)")
    args = ap.parse_args()
    args.instances = args.instances or f"data/instances_{args.set}.txt"
    suffix = f"_stride{args.stride}" if args.stride > 1 else ""
    suffix += "_only" if args.only else ""
    args.out = args.out or f"results/{args.algo}_{args.set}{suffix}.csv"
    if args.bounds is None and args.set == "A":
        args.bounds = "data/bounds_BB_A.txt"

    with warnings.catch_warnings():
        if args.set == "B":
            warnings.filterwarnings("ignore", message=".*header announces.*")  # known: M=5 missing
        instances = load_instances(args.instances, args.bounds)[::args.stride]
    if args.only:
        wanted = {tuple(int(x) for x in key.split(",")) for key in args.only}
        instances = [i for i in instances if i.key in wanted]
        if not instances:
            raise SystemExit(f"no instance of set {args.set} matches {args.only}")

    params = dict(iterations=args.iterations, seed=args.seed, neighbors=args.neighbors,
                  tenure=args.tenure or None, population=args.population, mutation=args.mutation,
                  time_limit=args.time_limit)
    algo = make_algo(args.algo, **params)
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers, initializer=_init_worker,
                                 initargs=(args.algo, params)) as pool:
            solutions = list(pool.map(_solve, instances, chunksize=4))
    else:
        solutions = [algo.solve(inst) for inst in instances]

    rows = []
    for inst, sol in zip(instances, solutions):
        validate(inst, sol)                       # feasibility incl. molds and gaps
        lb = inst.lower_bound
        rows.append({
            "n": inst.nb_tasks, "molds": inst.nb_molds,
            "class": inst.class_id, "instance": inst.instance_id,
            "lower_bound": lb, "basic_bound": inst.basic_bound, "file_bound": inst.file_bound,
            "mold_bound": inst.mold_bound,
            "makespan": sol.makespan,
            "gap_pct": 100.0 * (sol.makespan - lb) / lb,
            "reaches_lb": sol.makespan == lb,
            "mold_bound_binding": inst.mold_bound > inst.basic_bound,
            "time_s": sol.elapsed,
            **dict(sol.extra),                    # e.g. B&B: nodes, optimal, final_lb, initial_ub
        })
        if args.gantt and tuple(int(x) for x in args.gantt.split(",")) == inst.key:
            plot_gantt(inst, sol, f"results/gantt_{args.algo}_{args.set}_{'_'.join(args.gantt.split(','))}.png",
                       algo.name)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    extra = f" ({algo.describe()})" if hasattr(algo, "describe") else ""
    print(f"{algo.name}{extra} on instances {args.set}: {len(rows)} instances, all schedules validated\n")
    summarise(rows, "class", lambda r: r["class"])
    summarise(rows, "molds", lambda r: r["molds"])
    summarise(rows, "n jobs", lambda r: r["n"])
    print(f"overall: mean gap {mean(r['gap_pct'] for r in rows):.3f}% | "
          f"reaches LB on {sum(r['reaches_lb'] for r in rows)}/{len(rows)} | "
          f"mean time {1000 * mean(r['time_s'] for r in rows):.3f} ms")
    if "optimal" in rows[0]:                      # exact method: report what was proved
        proved = [r for r in rows if r["optimal"]]
        searched = [r for r in rows if r["nodes"] > 0]
        improved = [r for r in rows if r["makespan"] < r["initial_ub"]]
        print(f"proved optimal on {len(proved)}/{len(rows)} instances "
              f"({sum(r['nodes'] == 0 for r in proved)} at the root, "
              f"{sum(r['nodes'] > 0 for r in proved)} by tree search) | tree search needed on {len(searched)} | "
              f"improved the warm-start solution on {len(improved)} | "
              f"not proved (time limit): {len(rows) - len(proved)}")
        for r in rows:
            if not r["optimal"]:
                print(f"   not proved: n={r['n']} molds={r['molds']} class={r['class']} id={r['instance']}: "
                      f"best {r['makespan']}, proven lower bound {r['final_lb']}, nodes {r['nodes']}")
    for other in args.compare:
        compare(rows, other, args.set)
    print(f"details saved to {args.out}")


if __name__ == "__main__":
    main()
