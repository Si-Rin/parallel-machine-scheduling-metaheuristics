"""Run one algorithm on every instance of a benchmark and summarise the results.

Usage:  py run.py --algo spt                    # instances A (default)
        py run.py --algo spt --set B
        py run.py --algo lpt --compare greedy spt   # also compare with results/<algo>_<set>.csv
        py run.py --algo spt --set B --gantt 30,10,1,1
        (--instances / --bounds / --out override the defaults of the chosen set)
"""
from __future__ import annotations

import argparse
import csv
import warnings
from collections import defaultdict
from pathlib import Path
from statistics import mean

from src.base import validate
from src.greedy import GreedyScheduler
from src.instance import load_instances
from src.lpt import LPTScheduler
from src.plot import plot_gantt
from src.spt import SPTScheduler

ALGORITHMS = {                      # one line per algorithm
    "greedy": GreedyScheduler,
    "spt": SPTScheduler,
    "lpt": LPTScheduler,
}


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
        print(f"(no {path}: run `py run.py --algo {other} --set {set_name}` first to compare)")
        return
    with open(path, encoding="utf-8") as f:
        ref = {(int(r["n"]), int(r["molds"]), int(r["class"]), int(r["instance"])): int(r["makespan"])
               for r in csv.DictReader(f)}
    diffs = [(r["makespan"], ref[(r["n"], r["molds"], r["class"], r["instance"])]) for r in rows]
    better = sum(a < b for a, b in diffs)
    worse = sum(a > b for a, b in diffs)
    print(f"vs {other}: better on {better}, equal on {len(diffs) - better - worse}, worse on {worse} "
          f"instances | mean makespan difference {mean(100 * (a - b) / b for a, b in diffs):+.3f}%")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=sorted(ALGORITHMS), required=True)
    ap.add_argument("--set", choices=["A", "B"], default="A")
    ap.add_argument("--instances", default=None)
    ap.add_argument("--bounds", default=None, help="B&B result file (set A only)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--compare", choices=sorted(ALGORITHMS), nargs="+", default=[])
    ap.add_argument("--gantt", default=None, help="n,molds,class,id of one instance to draw")
    args = ap.parse_args()
    args.instances = args.instances or f"data/instances_{args.set}.txt"
    args.out = args.out or f"results/{args.algo}_{args.set}.csv"
    if args.bounds is None and args.set == "A":
        args.bounds = "data/bounds_BB_A.txt"

    with warnings.catch_warnings():
        if args.set == "B":
            warnings.filterwarnings("ignore", message=".*header announces.*")  # known: M=5 missing
        instances = load_instances(args.instances, args.bounds)

    algo = ALGORITHMS[args.algo]()
    rows = []
    for inst in instances:
        sol = algo.solve(inst)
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
        })
        if args.gantt and tuple(int(x) for x in args.gantt.split(",")) == inst.key:
            plot_gantt(inst, sol, f"results/gantt_{args.algo}_{args.set}_{'_'.join(args.gantt.split(','))}.png",
                       algo.name)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"{algo.name} on instances {args.set}: {len(rows)} instances, all schedules validated\n")
    summarise(rows, "class", lambda r: r["class"])
    summarise(rows, "molds", lambda r: r["molds"])
    summarise(rows, "n jobs", lambda r: r["n"])
    print(f"overall: mean gap {mean(r['gap_pct'] for r in rows):.3f}% | "
          f"reaches LB on {sum(r['reaches_lb'] for r in rows)}/{len(rows)} | "
          f"mean time {1000 * mean(r['time_s'] for r in rows):.3f} ms")
    for other in args.compare:
        compare(rows, other, args.set)
    print(f"details saved to {args.out}")


if __name__ == "__main__":
    main()
