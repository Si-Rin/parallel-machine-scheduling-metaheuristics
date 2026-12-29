# Experimental evaluation

Budget: 2000 evaluations per run (SA and Tabu get 3 more for the constructive start). Lower bound = max(longest job, ceil(total / 2), mold bound with unavailability gaps).

## Instances A: 2100 instances, 10 seeds per algorithm

Mean over instances of the gap to the lower bound; for the metaheuristics, mean and standard deviation over the seeds of that per-seed value.

| algorithm | mean gap % | std over seeds | instances at LB (mean) | std | mean time ms |
|---|---|---|---|---|---|
| GREEDY | 0.419 | - | 638 | - | 0.07 |
| SPT | 0.545 | - | 463 | - | 0.10 |
| LPT | 0.057 | - | 1740 | - | 0.11 |
| SA | 0.0000 | 0.0000 | 2100.0 | 0.0 | 0.47 |
| TABU | 0.0000 | 0.0000 | 2100.0 | 0.0 | 0.56 |
| GA | 0.0000 | 0.0000 | 2100.0 | 0.0 | 0.49 |


**Reliability per instance** (number of seeds, out of 10, in which the instance reaches the lower bound)

| algorithm | all 10 seeds | some seeds | no seed |
|---|---|---|---|
| SA | 2100 | 0 | 0 |
| TABU | 2100 | 0 | 0 |
| GA | 2100 | 0 | 0 |


Instances never brought to the lower bound by any algorithm in any seed: **0**


**Mean gap % by number of molds** (mean over seeds)

| algorithm | 2 molds | 5 molds | 10 molds | 15 molds | 20 molds |
|---|---|---|---|---|---|
| SA | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| TABU | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| GA | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |


**Statistical comparison.** All 2100 instances have the same seed-averaged gap for every algorithm: nothing to test, the algorithms tie.



**Hardest instances** (largest mean gap over all algorithms and seeds)

None: every run of every algorithm reaches the lower bound on every instance.


## Instances B: 1860 instances, 10 seeds per algorithm

Mean over instances of the gap to the lower bound; for the metaheuristics, mean and standard deviation over the seeds of that per-seed value.

| algorithm | mean gap % | std over seeds | instances at LB (mean) | std | mean time ms |
|---|---|---|---|---|---|
| GREEDY | 1.893 | - | 549 | - | 0.82 |
| SPT | 1.427 | - | 428 | - | 0.90 |
| LPT | 2.840 | - | 608 | - | 0.90 |
| SA | 0.0032 | 0.0006 | 1852.7 | 1.3 | 23.85 |
| TABU | 0.0044 | 0.0006 | 1839.8 | 2.7 | 68.31 |
| GA | 0.0040 | 0.0007 | 1855.0 | 0.8 | 13.07 |


**Reliability per instance** (number of seeds, out of 10, in which the instance reaches the lower bound)

| algorithm | all 10 seeds | some seeds | no seed |
|---|---|---|---|
| SA | 1845 | 12 | 3 |
| TABU | 1783 | 71 | 6 |
| GA | 1853 | 3 | 4 |


Instances never brought to the lower bound by any algorithm in any seed: **3**


**Mean gap % by number of molds** (mean over seeds)

| algorithm | 2 molds | 10 molds | 15 molds | 20 molds | 30 molds |
|---|---|---|---|---|---|
| SA | 0.0000 | 0.0142 | 0.0000 | 0.0000 | 0.0000 |
| TABU | 0.0000 | 0.0192 | 0.0002 | 0.0002 | 0.0001 |
| GA | 0.0000 | 0.0175 | 0.0000 | 0.0000 | 0.0000 |


**Statistical comparison.** 79 of 1860 instances have at least one algorithm with a different seed-averaged gap; the tests use those (the others are ties).

Friedman test over the 3 algorithms: chi2 = 124.95, p = 7.38e-28

| pair | first better | second better | mean gap difference % | p (Wilcoxon) | p (Holm) |
|---|---|---|---|---|---|
| SA vs TABU | 76 | 2 | -0.0288 | 4.18e-13 | 1.26e-12 |
| SA vs GA | 5 | 9 | -0.0178 | 0.638 | 0.638 |
| TABU vs GA | 4 | 74 | +0.0110 | 5.02e-10 | 1e-09 |


**Hardest instances** (largest mean gap over all algorithms and seeds)

| instance | LB | best found | SA solved, mean gap | TABU solved, mean gap | GA solved, mean gap |
|---|---|---|---|---|---|
| n=60, 10 molds, class 4, id 2 | 188 | 189 | 0/10, 1.809% | 0/10, 2.553% | 0/10, 2.128% |
| n=60, 10 molds, class 6, id 9 | 780 | 784 | 0/10, 1.718% | 0/10, 1.872% | 0/10, 2.013% |
| n=60, 10 molds, class 3, id 10 | 689 | 693 | 0/10, 1.422% | 0/10, 1.451% | 0/10, 1.321% |
| n=60, 10 molds, class 2, id 10 | 361 | 361 | 2/10, 0.526% | 1/10, 0.914% | 0/10, 1.330% |
| n=30, 10 molds, class 3, id 10 | 543 | 543 | 4/10, 0.147% | 1/10, 0.368% | 4/10, 0.276% |
| n=30, 10 molds, class 2, id 6 | 162 | 162 | 9/10, 0.062% | 8/10, 0.185% | 7/10, 0.247% |
| n=960, 10 molds, class 3, id 1 | 11830 | 11830 | 1/10, 0.128% | 0/10, 0.330% | 10/10, 0.000% |
| n=960, 10 molds, class 2, id 8 | 5105 | 5105 | 1/10, 0.086% | 0/10, 0.245% | 10/10, 0.000% |
| n=30, 10 molds, class 2, id 4 | 189 | 189 | 9/10, 0.053% | 10/10, 0.000% | 9/10, 0.053% |
| n=960, 10 molds, class 3, id 2 | 12106 | 12106 | 8/10, 0.002% | 0/10, 0.038% | 10/10, 0.000% |
| n=960, 10 molds, class 2, id 10 | 5071 | 5071 | 9/10, 0.002% | 1/10, 0.028% | 10/10, 0.000% |
| n=480, 20 molds, class 3, id 3 | 6035 | 6035 | 10/10, 0.000% | 7/10, 0.018% | 10/10, 0.000% |


## Convergence on the 60 hardest B instances (5 seeds)

Mean gap % after a given number of evaluations; 3 evaluations = the best constructive heuristic.

| algorithm | 3 | 50 | 200 | 500 | 2000 |
|---|---|---|---|---|---|
| SA | 7.035 | 0.621 | 0.281 | 0.185 | 0.096 |
| TABU | 7.035 | 1.075 | 0.363 | 0.224 | 0.111 |
| GA | 7.035 | 0.707 | 0.353 | 0.228 | 0.120 |

## Exact method (Branch and Bound), instances A

Proved optimal on **2100 of 2100** instances: 2100 at the root (the warm-start solution equals the lower bound) and 0 by tree search. Tree search was needed on 0 instances; it improved the warm-start solution on 0.


## Exact method (Branch and Bound), instances B

Proved optimal on **1859 of 1860** instances: 1856 at the root (the warm-start solution equals the lower bound) and 3 by tree search. Tree search was needed on 4 instances; it improved the warm-start solution on 3.

| instance | LB | warm start | B&B best | proved optimal | nodes | time s | best of all metaheuristic runs |
|---|---|---|---|---|---|---|---|
| n=30, 10 molds, class 3, id 10 | 543 | 544 | 543 | yes | 765 | 0.1 | 543 |
| n=60, 10 molds, class 3, id 10 | 689 | 693 | 689 | yes | 10,466 | 0.4 | 693 |
| n=60, 10 molds, class 4, id 2 | 188 | 189 | 188 | yes | 2,276 | 0.3 | 189 |
| n=60, 10 molds, class 6, id 9 | 780 | 784 | 784 | no (LB 780) | 10,769,152 | 30.0 | 784 |


## Figures

- `gap_per_seed_A.png`
- `gap_per_seed_B.png`
- `runtime_vs_n.png`
- `convergence_B.png`
