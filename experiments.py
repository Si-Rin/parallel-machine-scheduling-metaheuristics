"""Multi-seed experimental evaluation of the metaheuristics.

  py experiments.py run --set B --seeds 10 [--workers 8]     # SA, Tabu, GA x 10 seeds (resumable)
  py experiments.py run --set A --seeds 10
  py experiments.py convergence --seeds 5 --hardest 60       # best makespan vs evaluations
  py experiments.py report                                   # tables, tests, figures

Every (algorithm, seed) run is saved on its own in results/multiseed/<set>/<algo>_seed<k>.csv;
runs that already exist are skipped, so an interrupted experiment can simply be restarted.
The report is written to results/evaluation/ (summary.md, csv tables, png figures).
"""
from __future__ import annotations

import argparse
import csv
import itertools
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean, pstdev

from src.base import validate
from src.evaluation import holm, mean_curve
from src.instance import load_instances
from src.registry import METAHEURISTICS, make_algo

OUT = Path("results/evaluation")
FIELDS = ["n", "molds", "class", "instance", "lower_bound", "makespan", "time_s"]

_ALGO = None


def _init(name, seed):
    global _ALGO
    _ALGO = make_algo(name, seed=seed)


def _solve(inst):
    return _ALGO.solve(inst)


def load_set(name: str, stride: int = 1):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bounds = "data/bounds_BB_A.txt" if name == "A" else None
        return load_instances(f"data/instances_{name}.txt", bounds)[::stride]


def folder(name: str, stride: int) -> Path:
    return Path(f"results/multiseed/{name}" + (f"_stride{stride}" if stride > 1 else ""))


# ------------------------------------------------------------------ run
def cmd_run(args):
    instances = load_set(args.set, args.stride)
    base = folder(args.set, args.stride)
    base.mkdir(parents=True, exist_ok=True)
    for algo_name in args.algos:
        for seed in range(args.seeds):
            path = base / f"{algo_name}_seed{seed}.csv"
            if path.exists():
                print(f"skip {path} (exists)")
                continue
            if args.workers > 1:
                with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(algo_name, seed)) as pool:
                    sols = list(pool.map(_solve, instances, chunksize=4))
            else:
                algo = make_algo(algo_name, seed=seed)
                sols = [algo.solve(i) for i in instances]
            rows = []
            for inst, sol in zip(instances, sols):
                validate(inst, sol)
                rows.append(dict(n=inst.nb_tasks, molds=inst.nb_molds, **{"class": inst.class_id},
                                 instance=inst.instance_id, lower_bound=inst.lower_bound,
                                 makespan=sol.makespan, time_s=sol.elapsed))
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                w.writeheader()
                w.writerows(rows)
            gaps = [100 * (r["makespan"] - r["lower_bound"]) / r["lower_bound"] for r in rows]
            print(f"{algo_name:5} set {args.set} seed {seed:2d}: mean gap {mean(gaps):.4f}% | at LB "
                  f"{sum(g == 0 for g in gaps)}/{len(rows)} | {sum(r['time_s'] for r in rows):.1f} s")


# ------------------------------------------------------------------ convergence
def hardest_instances(set_name: str, k: int):
    insts = {i.key: i for i in load_set(set_name)}
    best = {}
    for algo in ("greedy", "spt", "lpt"):
        with open(f"results/{algo}_{set_name}.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                key = (int(r["n"]), int(r["molds"]), int(r["class"]), int(r["instance"]))
                best[key] = min(best.get(key, 1e9), float(r["gap_pct"]))
    return [insts[key] for key in sorted(best, key=lambda x: (-best[x], x))[:k]]


def cmd_convergence(args):
    instances = hardest_instances("B", args.hardest)
    OUT.mkdir(parents=True, exist_ok=True)
    for algo_name in args.algos:
        path = OUT / f"convergence_B_{algo_name}.csv"
        if path.exists():
            print(f"skip {path} (exists)")
            continue
        rows = []
        for seed in range(args.seeds):
            algo = make_algo(algo_name, seed=seed)
            for inst in instances:
                algo.trace = []
                algo.solve(inst)
                for evals, cost in algo.trace:
                    rows.append(dict(algo=algo_name, seed=seed, n=inst.nb_tasks, molds=inst.nb_molds,
                                     **{"class": inst.class_id}, instance=inst.instance_id,
                                     lower_bound=inst.lower_bound, evaluations=evals, makespan=cost))
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"{algo_name}: {len(instances)} hardest instances x {args.seeds} seeds -> {path}")


# ------------------------------------------------------------------ report
def read_runs(base: Path, algo: str):
    """-> {seed: {instance key: (lower_bound, makespan, time)}}"""
    runs = {}
    for path in sorted(base.glob(f"{algo}_seed*.csv"), key=lambda p: int(p.stem.split("seed")[1])):
        seed = int(path.stem.split("seed")[1])
        with open(path, encoding="utf-8") as f:
            runs[seed] = {(int(r["n"]), int(r["molds"]), int(r["class"]), int(r["instance"])):
                          (int(r["lower_bound"]), int(r["makespan"]), float(r["time_s"])) for r in csv.DictReader(f)}
    return runs


def read_heuristic(name: str, set_name: str):
    with open(f"results/{name}_{set_name}.csv", encoding="utf-8") as f:
        return {(int(r["n"]), int(r["molds"]), int(r["class"]), int(r["instance"])):
                (int(r["lower_bound"]), int(r["makespan"]), float(r["time_s"])) for r in csv.DictReader(f)}


def gap(lb, mk):
    return 100.0 * (mk - lb) / lb


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def report_set(set_name, md, figs):
    base = folder(set_name, 1)
    data = {a: read_runs(base, a) for a in METAHEURISTICS}
    data = {a: r for a, r in data.items() if r}
    if not data:
        md.append(f"\n## Instances {set_name}\n\n(no multi-seed runs found: run `py experiments.py run --set {set_name}`)\n")
        return None
    seeds = min(len(r) for r in data.values())
    keys = sorted(next(iter(next(iter(data.values())).values())))
    md.append(f"\n## Instances {set_name}: {len(keys)} instances, {seeds} seeds per algorithm\n")

    # --- table 1: per algorithm, mean +- std over seeds
    rows = []
    for h in ("greedy", "spt", "lpt"):
        r = read_heuristic(h, set_name)
        rows.append([h.upper(), f"{mean(gap(*v[:2]) for v in r.values()):.3f}", "-",
                     sum(v[0] == v[1] for v in r.values()), "-", f"{1000 * mean(v[2] for v in r.values()):.2f}"])
    for a, runs in data.items():
        per_seed_gap = [mean(gap(*v[:2]) for v in runs[s].values()) for s in sorted(runs)[:seeds]]
        per_seed_hit = [sum(v[0] == v[1] for v in runs[s].values()) for s in sorted(runs)[:seeds]]
        t = mean(v[2] for s in sorted(runs)[:seeds] for v in runs[s].values())
        rows.append([a.upper(), f"{mean(per_seed_gap):.4f}", f"{pstdev(per_seed_gap):.4f}",
                     f"{mean(per_seed_hit):.1f}", f"{pstdev(per_seed_hit):.1f}", f"{1000 * t:.2f}"])
        data[a] = {s: runs[s] for s in sorted(runs)[:seeds]}
    md.append("Mean over instances of the gap to the lower bound; for the metaheuristics, mean and standard "
              "deviation over the seeds of that per-seed value.\n")
    md.append(md_table(["algorithm", "mean gap %", "std over seeds", "instances at LB (mean)", "std", "mean time ms"], rows))

    # --- table 2: how reliably is each instance solved
    md.append("\n\n**Reliability per instance** (number of seeds, out of "
              f"{seeds}, in which the instance reaches the lower bound)\n")
    rel_rows, solved_by = [], {}
    for a, runs in data.items():
        counts = {k: sum(runs[s][k][0] == runs[s][k][1] for s in runs) for k in keys}
        solved_by[a] = counts
        rel_rows.append([a.upper(), sum(c == seeds for c in counts.values()),
                         sum(0 < c < seeds for c in counts.values()), sum(c == 0 for c in counts.values())])
    never = [k for k in keys if all(solved_by[a][k] == 0 for a in data)]
    md.append(md_table(["algorithm", f"all {seeds} seeds", "some seeds", "no seed"], rel_rows))
    md.append(f"\n\nInstances never brought to the lower bound by any algorithm in any seed: **{len(never)}**\n")

    # --- table 3: by number of molds
    md.append("\n**Mean gap % by number of molds** (mean over seeds)\n")
    molds = sorted({k[1] for k in keys})
    rows = []
    for a, runs in data.items():
        rows.append([a.upper()] + [f"{mean(gap(*runs[s][k][:2]) for s in runs for k in keys if k[1] == m):.4f}"
                                  for m in molds])
    md.append(md_table(["algorithm"] + [f"{m} molds" for m in molds], rows))

    # --- statistical tests on per-instance seed-averaged gaps
    inst_gap = {a: {k: mean(gap(*runs[s][k][:2]) for s in runs) for k in keys} for a, runs in data.items()}
    algos = list(data)
    diff_keys = [k for k in keys if len({round(inst_gap[a][k], 9) for a in algos}) > 1]
    if len(algos) >= 2 and not diff_keys:
        md.append(f"\n\n**Statistical comparison.** All {len(keys)} instances have the same seed-averaged gap for "
                  "every algorithm: nothing to test, the algorithms tie.\n")
    elif len(algos) >= 2:
        from scipy import stats
        md.append(f"\n\n**Statistical comparison.** {len(diff_keys)} of {len(keys)} instances have at least one "
                  "algorithm with a different seed-averaged gap; the tests use those (the others are ties).\n")
        if len(algos) >= 3:
            chi, p = stats.friedmanchisquare(*[[inst_gap[a][k] for k in diff_keys] for a in algos])
            md.append(f"Friedman test over the {len(algos)} algorithms: chi2 = {chi:.2f}, p = {p:.3g}\n")
        pairs, pv, info = list(itertools.combinations(algos, 2)), [], []
        for a, b in pairs:
            x, y = [inst_gap[a][k] for k in diff_keys], [inst_gap[b][k] for k in diff_keys]
            try:
                p = stats.wilcoxon(x, y, zero_method="wilcox").pvalue
            except ValueError:
                p = 1.0
            pv.append(p)
            info.append((sum(u < v for u, v in zip(x, y)), sum(u > v for u, v in zip(x, y)),
                         mean(u - v for u, v in zip(x, y)) if x else 0.0))
        adj = holm(pv)
        md.append(md_table(["pair", f"{'first better'}", "second better", "mean gap difference %", "p (Wilcoxon)", "p (Holm)"],
                           [[f"{a.upper()} vs {b.upper()}", w, l, f"{d:+.4f}", f"{p:.3g}", f"{q:.3g}"]
                            for (a, b), (w, l, d), p, q in zip(pairs, info, pv, adj)]))

    # --- hardest instances
    md.append("\n\n**Hardest instances** (largest mean gap over all algorithms and seeds)\n")
    def overall(k):
        return mean(gap(*data[a][s][k][:2]) for a in data for s in data[a])
    hard = sorted((k for k in keys if overall(k) > 0), key=lambda k: -overall(k))[:12]
    rows = []
    for k in hard:
        lb = data[algos[0]][0][k][0]
        best_found = min(data[a][s][k][1] for a in data for s in data[a])
        rows.append([f"n={k[0]}, {k[1]} molds, class {k[2]}, id {k[3]}", lb, best_found]
                    + [f"{solved_by[a][k]}/{seeds}, {mean(gap(*data[a][s][k][:2]) for s in data[a]):.3f}%" for a in algos])
    if rows:
        md.append(md_table(["instance", "LB", "best found"] + [f"{a.upper()} solved, mean gap" for a in algos], rows))
        md.append("")
    else:
        md.append("None: every run of every algorithm reaches the lower bound on every instance.\n")

    # --- figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    vals = [[mean(gap(*data[a][s][k][:2]) for k in keys) for s in sorted(data[a])] for a in algos]
    ax.boxplot(vals, tick_labels=[a.upper() for a in algos], showmeans=True)
    for i, v in enumerate(vals, 1):
        ax.scatter([i] * len(v), v, s=12, alpha=0.6, color="k", zorder=3)
    ax.set_ylabel("mean gap to lower bound (%)")
    ax.set_title(f"Instances {set_name}: {seeds} seeds, 2000 evaluations")
    fig.tight_layout()
    fig.savefig(OUT / f"gap_per_seed_{set_name}.png", dpi=130)
    plt.close(fig)
    figs.append(f"gap_per_seed_{set_name}.png")
    return {a: data[a] for a in data}, keys


def runtime_figure(sets, figs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(sets), figsize=(5.5 * len(sets), 4), squeeze=False)
    for ax, (set_name, data, keys) in zip(axes[0], sets):
        ns = sorted({k[0] for k in keys})
        series = {h.upper(): [mean(v[2] for k, v in read_heuristic(h, set_name).items() if k[0] == n) for n in ns]
                  for h in ("greedy", "lpt")}
        for a, runs in data.items():
            series[a.upper()] = [mean(v[2] for s in runs for k, v in runs[s].items() if k[0] == n) for n in ns]
        for label, ts in series.items():
            ax.plot(ns, [1000 * t for t in ts], marker="o", label=label)
        ax.set_xscale("log"), ax.set_yscale("log")
        ax.set_xlabel("number of jobs n"), ax.set_ylabel("mean time per instance (ms)")
        ax.set_title(f"Instances {set_name}"), ax.legend(fontsize=8), ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "runtime_vs_n.png", dpi=130)
    plt.close(fig)
    figs.append("runtime_vs_n.png")


def bb_section(md):
    """Exact method: what Branch and Bound proved (reads results/bb_<set>.csv)."""
    for set_name in ("A", "B"):
        path = Path(f"results/bb_{set_name}.csv")
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        key = lambda r: (int(r["n"]), int(r["molds"]), int(r["class"]), int(r["instance"]))
        proved = [r for r in rows if r["optimal"] == "True"]
        searched = [r for r in rows if int(r["nodes"]) > 0]
        md.append(f"\n## Exact method (Branch and Bound), instances {set_name}\n")
        md.append(f"Proved optimal on **{len(proved)} of {len(rows)}** instances: "
                  f"{sum(int(r['nodes']) == 0 for r in proved)} at the root (the warm-start solution equals the "
                  f"lower bound) and {sum(int(r['nodes']) > 0 for r in proved)} by tree search. "
                  f"Tree search was needed on {len(searched)} instances; "
                  f"it improved the warm-start solution on "
                  f"{sum(int(r['makespan']) < int(r['initial_ub']) for r in rows)}.\n")
        if not searched:
            continue
        meta = {}
        for a in METAHEURISTICS:
            for run in read_runs(folder(set_name, 1), a).values():
                for k, v in run.items():
                    meta[k] = min(meta.get(k, 10 ** 12), v[1])
        table = []
        for r in sorted(searched, key=key):
            k = key(r)
            table.append([f"n={k[0]}, {k[1]} molds, class {k[2]}, id {k[3]}", r["lower_bound"], r["initial_ub"],
                          r["makespan"], "yes" if r["optimal"] == "True" else f"no (LB {r['final_lb']})",
                          f"{int(r['nodes']):,}", f"{float(r['time_s']):.1f}", meta.get(k, "-")])
        md.append(md_table(["instance", "LB", "warm start", "B&B best", "proved optimal", "nodes", "time s",
                            "best of all metaheuristic runs"], table))
        md.append("")


def convergence_section(md, figs):
    traces = {}
    for a in METAHEURISTICS:
        path = OUT / f"convergence_B_{a}.csv"
        if not path.exists():
            continue
        runs = {}
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                key = (int(r["seed"]), int(r["n"]), int(r["molds"]), int(r["class"]), int(r["instance"]))
                runs.setdefault(key, [int(r["lower_bound"]), []])[1].append((int(r["evaluations"]), int(r["makespan"])))
        traces[a] = runs
    if not traces:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    grid = sorted({3, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 500, 750, 1000, 1500, 2000})
    n_inst = len({k[1:] for k in next(iter(traces.values()))})
    n_seeds = len({k[0] for k in next(iter(traces.values()))})
    fig, ax = plt.subplots(figsize=(6.5, 4))
    rows = []
    for a, runs in traces.items():
        lbs = [v[0] for v in runs.values()]
        curve = mean_curve([v[1] for v in runs.values()], lbs, grid)
        ax.plot(grid, curve, marker=".", label=a.upper())
        rows.append([a.upper()] + [f"{curve[grid.index(x)]:.3f}" for x in (3, 50, 200, 500, 2000)])
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xlabel("evaluations (incl. the 3 of the constructive start)")
    ax.set_ylabel("mean gap to lower bound (%)")
    ax.set_title(f"Convergence on the {n_inst} hardest B instances ({n_seeds} seeds)")
    ax.legend(), ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "convergence_B.png", dpi=130)
    plt.close(fig)
    figs.append("convergence_B.png")
    md.append(f"\n## Convergence on the {n_inst} hardest B instances ({n_seeds} seeds)\n")
    md.append("Mean gap % after a given number of evaluations; 3 evaluations = the best constructive heuristic.\n")
    md.append(md_table(["algorithm", "3", "50", "200", "500", "2000"], rows))


def cmd_report(args):
    OUT.mkdir(parents=True, exist_ok=True)
    md, figs, sets = ["# Experimental evaluation\n",
                      "Budget: 2000 evaluations per run (SA and Tabu get 3 more for the constructive start). "
                      "Lower bound = max(longest job, ceil(total / 2), mold bound with unavailability gaps)."], [], []
    for set_name in ("A", "B"):
        res = report_set(set_name, md, figs)
        if res:
            sets.append((set_name, *res))
    if sets:
        runtime_figure(sets, figs)
    convergence_section(md, figs)
    bb_section(md)
    md.append("\n## Figures\n")
    md += [f"- `{f}`" for f in figs]
    (OUT / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\nwritten to {OUT}/summary.md")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--set", choices=["A", "B"], default="B")
    r.add_argument("--algos", nargs="+", choices=METAHEURISTICS, default=METAHEURISTICS)
    r.add_argument("--seeds", type=int, default=10)
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--stride", type=int, default=1)
    c = sub.add_parser("convergence")
    c.add_argument("--algos", nargs="+", choices=METAHEURISTICS, default=METAHEURISTICS)
    c.add_argument("--seeds", type=int, default=5)
    c.add_argument("--hardest", type=int, default=60)
    sub.add_parser("report")
    args = ap.parse_args()
    {"run": cmd_run, "convergence": cmd_convergence, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
