# Parallel Machine Scheduling with Mold Constraints

A Python toolkit for minimizing the makespan on **two identical parallel machines** when jobs share **molds**. It includes three constructive heuristics, three metaheuristics, an exact Branch and Bound solver, a schedule validator, Gantt charts, and a multi-seed experiment framework with statistical reporting.

![Greedy schedule on a B instance](results/gantt_greedy_B_30_10_1_1.png)

*Greedy schedule for a B instance (30 jobs, 10 molds). Colors are molds. The idle periods at the end are caused by molds that are still unavailable.*

## Highlights

- **7 algorithms behind one interface:** Greedy, SPT, LPT, Simulated Annealing, Tabu Search, Genetic Algorithm, Branch and Bound.
- **Every schedule is validated independently** (machine overlap, mold overlap, unavailability gaps, makespan) before it is reported.
- **Provable quality:** results are compared with a valid lower bound. An algorithm that reaches the bound has found a proven optimum.
- **Exact solver verified** against two independent exact methods (MILP and brute force) on 113 random instances.
- **Reproducible:** per-instance seeds, resumable multi-seed experiments, committed result CSVs and figures.
- **Results on 3960 benchmark instances:** the three metaheuristics solve all 2100 A instances to optimality; the exact solver proves optimality on 1859 of 1860 B instances.

## Problem model

Schedule `n` jobs, without preemption, on 2 identical machines, one job at a time per machine. Job `j` has duration `p_j` and needs one mold.

- **Mold constraint:** two jobs that use the same mold never overlap in time, on either machine.
- **Mold unavailability (set B):** after a job using mold `k` ends, mold `k` cannot be used again for `u_k` time units, on any machine. If job `i` is followed by job `j` on mold `k`, then `start_j >= end_i + u_k`.
- **Objective:** minimize the makespan (completion time of the last job).

Set A is the special case `u_k = 0`, so a single model, decoder and validator serve both benchmarks.

### Lower bound

```
LB = max( longest job,
          ceil(total duration / 2),
          max over molds k of  load_k + (count_k - 1) * u_k )
```

The last term holds because all jobs of a mold run strictly one after another, with a gap `u_k` between two uses. If a solution's makespan equals `LB`, it is optimal.

## Benchmarks

| Set | Jobs `n` | Molds | Classes | Instances |
|---|---|---|---|---|
| A | 50, 100, 150, 200, 250, 300, 400 | 2, 5, 10, 15, 20 | 6 | 2100 |
| B | 15, 30, 60, 120, 240, 480, 960 | 2, 10, 15, 20, 30 | 6 | 1860 |

Durations: classes 1–3 are uniform on 1–10, 1–20 and 1–50; classes 4–6 follow a binomial distribution over the same ranges. Each combination of size, mold count and class has 10 instances.

`data/instances_B.txt` contains no instances with 5 molds, although its header announces 2280 instances. The loader emits a warning when the header count differs from the number of instances found, and the code runs on any complete file.

File format (a first line with the instance count, then one block per instance):

```
n  molds  class  id
p_1 ... p_n              durations
mold_1 ... mold_n        mold of each job (1..molds)
u_1 ... u_molds          set B only: unavailability after each use of each mold
```

## Algorithms

All algorithms search over **priority lists** (permutations of the jobs). A shared decoder (`src/decoder.py`) turns a list into a schedule: whenever a machine becomes free it takes the first job of the list that can start, where a job can start at `max(machine free time, mold ready time)` and a mold is ready again at `end of its last use + u_k`. If no job can start immediately, the machine idles until the earliest possible start. Every list therefore decodes to a feasible schedule.

| Algorithm | File | Description |
|---|---|---|
| Greedy | `src/greedy.py` | List in input order. |
| SPT | `src/spt.py` | Shortest duration first. |
| LPT | `src/lpt.py` | Longest duration first. |
| Simulated Annealing | `src/sa.py` | Starts from the best constructive heuristic. Moves: swap two jobs, move one job, or move the job that finishes last to an earlier position. Metropolis acceptance, geometric cooling from `0.3 × mean duration` to 0.5% of that value over the evaluation budget. |
| Tabu Search | `src/tabu.py` | Same start and moves. Each iteration samples 10 neighbors and moves to the best admissible one, even if it is worse. Moved jobs are tabu for 3 iterations (plus a random 0–1); a tabu move is allowed if it beats the best solution found. |
| Genetic Algorithm | `src/ga.py` | Population of 30 seeded with the three heuristic orders, perturbed copies of the best one and random permutations. Tournament selection (size 3), Order Crossover (rate 0.9) to preserve relative job order, swap/insertion mutation (rate 0.7), 2 elites. |
| Branch and Bound | `src/bb.py` | Exact depth-first search, described below. |

The three metaheuristics share the start solution, the moves and a budget of **2000 evaluations** (SA and Tabu receive 3 extra for the constructive start), so they can be compared directly. All of them stop as soon as the makespan equals the lower bound. Each run is seeded from `(seed, instance)`, so results are identical for any number of worker processes.

### Branch and Bound

- **Search space:** a node is a partial schedule; a branch places one more job on a machine at the earliest time allowed by the machine and its mold. Placing jobs in non-decreasing start order reaches every semi-active schedule, hence an optimal one.
- **Reductions:** canonical start-time order, one representative among identical jobs (same duration and mold), and machine symmetry breaking.
- **Node lower bound:** total-load bound `ceil((free_1 + free_2 + remaining work) / 2)`, machine bound, longest remaining job after the first free machine, and a per-mold chain bound that includes the gaps `u_k`.
- **Warm start:** a portfolio. The Genetic Algorithm runs first; only if it does not reach the lower bound are SA and Tabu Search also run, and the best solution becomes the incumbent. When the incumbent equals the lower bound the instance is proved optimal without any search.
- **Termination:** tree exhausted (incumbent proved optimal), incumbent reaches the bound, or time/node limit (only the root bound is then claimed).

## Results

Gap = `(makespan − LB) / LB`, averaged over instances. For the metaheuristics: mean ± standard deviation over **10 seeds** of the per-seed mean.

### Set A (2100 instances)

| Algorithm | Mean gap % | Instances at LB |
|---|---|---|
| Greedy | 0.419 | 638 |
| SPT | 0.545 | 463 |
| LPT | 0.057 | 1740 |
| SA, Tabu, GA | 0.000 | **2100** (every seed) |
| Branch and Bound | 0.000 | 2100 proved optimal |

### Set B (1860 instances)

| Algorithm | Mean gap % | Instances at LB (mean over seeds) |
|---|---|---|
| Greedy | 1.893 | 549 |
| SPT | 1.427 | 428 |
| LPT | 2.840 | 608 |
| SA | 0.0032 ± 0.0006 | 1852.7 |
| Tabu | 0.0044 ± 0.0006 | 1839.8 |
| GA | 0.0040 ± 0.0007 | **1855.0** |
| Branch and Bound | 0.000 on 1859 instances | **1859 proved optimal** |

Pairwise comparison on the 79 B instances where the metaheuristics differ (Wilcoxon signed-rank on seed-averaged gaps, Holm-corrected; Friedman p = 7×10⁻²⁸):

| Pair | First better | Second better | p (Holm) |
|---|---|---|---|
| SA vs Tabu | 76 | 2 | 1.3×10⁻¹² |
| SA vs GA | 5 | 9 | 0.64 (not significant) |
| Tabu vs GA | 4 | 74 | 1.0×10⁻⁹ |

![Convergence on the 60 hardest B instances](results/evaluation/convergence_B.png)

On the 60 hardest B instances the mean gap after 50 evaluations is 0.62% (SA), 0.71% (GA) and 1.08% (Tabu); after 2000 evaluations all three are near 0.1%.

### Findings

- **LPT is the best heuristic on A and the worst on B.** It places long jobs first and ignores the unavailability gaps, so idle time accumulates at the end of the schedule. SPT performs better on B.
- **Tabu Search is the weakest metaheuristic on B**, significantly behind SA and GA. SA converges fastest in the early evaluations; GA is the most reliable on large instances (the four hard 960-job instances are solved in 10/10 seeds, against 0 to 10 for SA and 0 to 1 for Tabu).
- **Exact search outperforms the metaheuristics on the hardest instances.** On three 60-job, 10-mold instances the Branch and Bound proves an optimum equal to the lower bound (689 where the best metaheuristic run found 693; 188 where it found 189).
- **One instance remains open:** B (60 jobs, 10 molds, class 6, id 9), best known 784, lower bound 780. A 600-second run (249 million nodes) did not close it.
- **Most optimality proofs come from the bound alone:** a heuristic solution already equals `LB`. Tree search was needed on only 4 B instances (3 proved, 1 open).

The complete report (reliability per instance, hardest instances, runtime scaling, exact-solver table) is generated into `results/evaluation/summary.md`.

## Installation

Python 3.10 or later.

```
pip install -r requirements.txt
```

## Usage

On Windows, use `py` instead of `python`.

```
# run an algorithm on a whole benchmark (set A by default)
python run.py --algo lpt
python run.py --algo sa --set B --compare greedy spt lpt
python run.py --algo bb --set B --time-limit 60

# options
python run.py --algo sa --seed 4 --iterations 5000
python run.py --algo ga --population 50 --mutation 0.5
python run.py --algo tabu --neighbors 10 --tenure 3
python run.py --algo sa --set B --workers 8          # parallel, identical results
python run.py --algo sa --stride 20                  # every 20th instance (quick check)
python run.py --algo bb --set B --only 60,10,6,9 --time-limit 600   # a single instance

# draw a schedule
python run.py --algo sa --set B --gantt 30,10,1,1
```

Available algorithms: `greedy`, `spt`, `lpt`, `sa`, `tabu`, `ga`, `bb`. Each run prints summaries by class, number of molds and number of jobs, validates every schedule, and saves `results/<algo>_<set>.csv`.

### Using the library

```python
from src.instance import load_instances
from src.registry import make_algo
from src.base import validate

instance = load_instances("data/instances_B.txt")[0]
solution = make_algo("sa", seed=0).solve(instance)
validate(instance, solution)
print(solution.makespan, instance.lower_bound)
```

### Adding an algorithm

Implement `_schedule`, which returns `(machines, starts)`, then register it in `src/registry.py` and add its name to `ALGORITHMS`.

```python
from src.base import Scheduler
from src.decoder import list_schedule

class MyRule(Scheduler):
    name = "MyRule"

    def _schedule(self, inst):
        order = sorted(range(inst.nb_tasks),
                       key=lambda j: inst.durations[j] + inst.gap(inst.molds[j]))
        return list_schedule(inst, order)
```

## Reproducing the experiments

```
python experiments.py run --set A --seeds 10
python experiments.py run --set B --seeds 10 --workers 8      # resumable
python experiments.py convergence --seeds 5 --hardest 60
python run.py --algo bb --set A
python run.py --algo bb --set B
python experiments.py report
```

`experiments.py run` saves every (algorithm, seed) run in `results/multiseed/` and skips runs that already exist, so an interrupted experiment can be restarted. Use `--workers 1` (the default) when measuring run times, since parallel processes inflate per-instance times. The report writes tables, statistical tests and figures to `results/evaluation/`.

## Testing

```
python -m pytest -q tests
```

The suite has 57 tests: hand-computed schedules for each algorithm, validator rejection cases, regression tests against verified results, seed reproducibility, evaluation-budget checks, and the Branch and Bound against a MILP (SciPy/HiGHS) and a brute-force enumerator. It runs in CI on Python 3.10, 3.12 and 3.14 (`.github/workflows/tests.yml`).

## Repository structure

```
src/
  instance.py      instance model, lower bound, loaders for sets A and B
  base.py          Solution type, validator, Scheduler interface
  decoder.py       priority list -> feasible schedule (shared by all algorithms)
  greedy.py  spt.py  lpt.py
  sa.py  tabu.py  ga.py      metaheuristics
  search_utils.py  shared start solution, evaluation and moves
  bb.py            Branch and Bound
  registry.py      algorithm names -> constructors
  evaluation.py    statistics helpers
  plot.py          Gantt charts
run.py             run one algorithm on a benchmark
experiments.py     multi-seed experiments, convergence traces, report
tests/             unit and regression tests
data/              instances_A.txt, instances_B.txt, bounds_BB_A.txt
results/           per-algorithm CSVs, Gantt charts, evaluation/ (report and figures)
.github/workflows/ continuous integration
```

## Known limitations

- The Branch and Bound does not close one B instance (60 jobs, 10 molds, class 6, id 9; gap 780–784). A stronger node bound or a better branching order is needed.
- Metaheuristic parameters were selected on subsets of benchmark B, not on held-out instances.
- The implementation is pure Python. Run times depend on the machine and are comparable only within one machine.
- `data/instances_B.txt` has no 5-mold instances, so set B results cover 1860 instances.