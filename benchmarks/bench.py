"""Benchmarks for fairfront-lab: 10 tables, fixed seeds, exact metrics.

Run: python3 -m benchmarks.bench
All accuracy/violation values are exact Fractions for the realised
prediction tables; table entries average them over seeded instances.
Selection is always scored and evaluated on the same sample except
Table 6, which evaluates the chosen trees on a fresh sample.
"""

import random
import time
from fractions import Fraction
from math import comb

from fairfront.core import (
    all_subset_metrics, dominates, fresh_sample, generate_forest,
    greedy_subset, hypervolume, oracle_best, pareto_fronts, random_subset_mean,
    select_balance, select_fairfront, select_scalar, select_topk_accuracy,
    select_topk_fairness, subset_metrics_fast, tree_masks, tree_scores,
)


def mean(xs):
    return sum(xs) / len(xs)


def fmt(x):
    return f"{float(x):.4f}"


def table1_regimes():
    print("Table 1: FairFront vs baselines by regime "
          "(T=50, k=10, n=100/group, 40 instances)")
    print(f"{'regime':<22}{'front0':>7}{'ff_acc':>8}{'ff_viol':>8}"
          f"{'rand_viol':>10}{'topa_viol':>10}{'topf_viol':>10}"
          f"{'full_viol':>10}{'ff_win':>7}")
    regimes = [("default", {}), ("bias_mean=0.4", {"bias_mean": 0.4}),
               ("bias_sd=0.1", {"bias_sd": 0.1}),
               ("bias_sd=0.5", {"bias_sd": 0.5}),
               ("separation=0.9", {"separation": 0.9}),
               ("clone_frac=0.5", {"clone_frac": 0.5})]
    for name, kw in regimes:
        rng = random.Random(11)
        rows = {k: [] for k in
                ("f0", "ff_a", "ff_v", "rand_v", "topa_v", "topf_v",
                 "full_v", "win")}
        for _ in range(40):
            y_a, y_b, trees, _ = generate_forest(rng, 50, 100, 100, **kw)
            scores = tree_scores(y_a, y_b, trees)
            masks = tree_masks(trees)
            front = pareto_fronts(scores)
            rows["f0"].append(sum(1 for f in front if f == 0))
            sels = {"ff": select_fairfront(scores, 10),
                    "topa": select_topk_accuracy(scores, 10),
                    "topf": select_topk_fairness(scores, 10),
                    "full": list(range(50))}
            for key, sel in sels.items():
                acc, viol = subset_metrics_fast(y_a, y_b, masks, sel)
                rows[key + "_v"].append(viol)
                if key == "ff":
                    rows["ff_a"].append(acc)
            rand_v = random_subset_mean(y_a, y_b, trees, 10,
                                        samples=60, rng=rng)[1]
            rows["rand_v"].append(rand_v)
            rows["win"].append(1 if rows["ff_v"][-1] < rand_v else 0)
        print(f"{name:<22}{mean(rows['f0']):>7.2f}{fmt(mean(rows['ff_a'])):>8}"
              f"{fmt(mean(rows['ff_v'])):>8}{fmt(mean(rows['rand_v'])):>10}"
              f"{fmt(mean(rows['topa_v'])):>10}{fmt(mean(rows['topf_v'])):>10}"
              f"{fmt(mean(rows['full_v'])):>10}{mean(rows['win']):>7.2f}")
    print()


def table2_front_sizes():
    print("Table 2: front sizes vs forest size (n=100/group, 20 instances)")
    print(f"{'T':>5}{'front0':>8}{'n_fronts':>10}{'front0/T':>10}")
    for n_trees in (10, 20, 50, 100, 200, 500):
        rng = random.Random(121)
        f0, nf = [], []
        for _ in range(20):
            y_a, y_b, trees, _ = generate_forest(rng, n_trees, 100, 100,
                                                 bias_mean=0.3)
            front = pareto_fronts(tree_scores(y_a, y_b, trees))
            f0.append(sum(1 for f in front if f == 0))
            nf.append(max(front) + 1)
        print(f"{n_trees:>5}{mean(f0):>8.2f}{mean(nf):>10.2f}"
              f"{mean(f0) / n_trees:>10.4f}")
    print()


def table3_oracle_gap():
    print("Table 3: gap to census oracle, accuracy - violation "
          "(T=16, k=5, n=60/group, 30 instances)")
    print(f"{'regime':<20}{'ff':>8}{'ff_fair':>8}{'greedy':>8}{'scalar':>8}"
          f"{'topa':>8}{'topf':>8}{'ff_opt':>8}")
    regimes = [("default", {}), ("bias_mean=0.4", {"bias_mean": 0.4}),
               ("clone_frac=0.5", {"clone_frac": 0.5}),
               ("tree_noise=0.4", {"tree_noise": 0.4}),
               ("tree_noise=1.8", {"tree_noise": 1.8}),
               ("bias_sd=0.05", {"bias_sd": 0.05})]
    for name, kw in regimes:
        rng = random.Random(22)
        gaps = {k: [] for k in ("ff", "ff_fair", "greedy", "scalar",
                                "topa", "topf")}
        optimal = 0
        for _ in range(30):
            y_a, y_b, trees, _ = generate_forest(rng, 16, 60, 60, **kw)
            scores = tree_scores(y_a, y_b, trees)
            masks = tree_masks(trees)
            _, val = oracle_best(y_a, y_b, trees, 5, lam=1)
            sels = {"ff": select_fairfront(scores, 5),
                    "ff_fair": select_fairfront(scores, 5, "fairness"),
                    "greedy": greedy_subset(y_a, y_b, trees, 5),
                    "scalar": select_scalar(scores, 5, 1),
                    "topa": select_topk_accuracy(scores, 5),
                    "topf": select_topk_fairness(scores, 5)}
            for key, sel in sels.items():
                acc, viol = subset_metrics_fast(y_a, y_b, masks, sel)
                gaps[key].append(val - (acc - viol))
            if gaps["ff"][-1] == 0:
                optimal += 1
        print(f"{name:<20}" + "".join(f"{fmt(mean(gaps[k])):>8}"
                                      for k in gaps)
              + f"{optimal:>6}/30")
    print()


def table4_oracle_composition():
    print("Table 4: who is in the oracle subset? (T=16, k=5, bias_mean=0.3, "
          "30 instances, census of all 4368 subsets)")
    rng = random.Random(111)
    dom_share, f0_excluded, dom_frac, hv_ratio = [], [], [], []
    for _ in range(30):
        y_a, y_b, trees, _ = generate_forest(rng, 16, 60, 60, bias_mean=0.3)
        scores = tree_scores(y_a, y_b, trees)
        masks = tree_masks(trees)
        front = pareto_fronts(scores)
        best, _ = oracle_best(y_a, y_b, trees, 5, lam=1)
        dom_share.append(Fraction(sum(1 for t in best if front[t] > 0), 5))
        f0_excluded.append(sum(1 for t in range(16)
                               if front[t] == 0 and t not in best))
        ff_point = subset_metrics_fast(y_a, y_b, masks,
                                       select_fairfront(scores, 5))
        pts = list(all_subset_metrics(y_a, y_b, trees, 5).values())
        dom_frac.append(Fraction(
            sum(1 for p in pts if dominates(p, ff_point)), len(pts)))
        hv_ratio.append(hypervolume([ff_point]) / hypervolume(pts))
    print(f"oracle members individually dominated: {fmt(mean(dom_share))}")
    print(f"front-0 trees excluded from oracle:    {mean(f0_excluded):.2f}")
    print(f"subsets dominating the FairFront point: {fmt(mean(dom_frac))}")
    print(f"hypervolume FairFront point / oracle frontier: "
          f"{fmt(mean(hv_ratio))}")
    print()


def table5_lambda():
    print("Table 5: FairFront gap vs fairness weight lambda "
          "(T=16, k=5, bias_mean=0.3, 30 instances)")
    print(f"{'lambda':>7}{'ff_gap':>9}{'ff_opt':>8}")
    for lam in (Fraction(1, 4), Fraction(1, 2), Fraction(1),
                Fraction(2), Fraction(4)):
        rng = random.Random(99)
        gaps, optimal = [], 0
        for _ in range(30):
            y_a, y_b, trees, _ = generate_forest(rng, 16, 60, 60,
                                                 bias_mean=0.3)
            scores = tree_scores(y_a, y_b, trees)
            masks = tree_masks(trees)
            _, val = oracle_best(y_a, y_b, trees, 5, lam=lam)
            acc, viol = subset_metrics_fast(y_a, y_b, masks,
                                            select_fairfront(scores, 5))
            gaps.append(val - (acc - lam * viol))
            if gaps[-1] == 0:
                optimal += 1
        print(f"{float(lam):>7.2f}{fmt(mean(gaps)):>9}{optimal:>6}/30")
    print()


def table6_selection_bias():
    print("Table 6: selection-sample vs fresh-sample (T=50, k=10, "
          "bias_mean=0.3, 25 instances, fresh n=1000/group)")
    print(f"{'n/group':>8}{'method':<9}{'sel_acc':>9}{'fresh_acc':>10}"
          f"{'sel_viol':>9}{'fresh_viol':>11}")
    for n in (50, 100, 400):
        rng = random.Random(131)
        rows = {}
        for _ in range(25):
            y_a, y_b, trees, params = generate_forest(rng, 50, n, n,
                                                      bias_mean=0.3)
            scores = tree_scores(y_a, y_b, trees)
            masks = tree_masks(trees)
            sels = {"ff": select_fairfront(scores, 10),
                    "ff_fair": select_fairfront(scores, 10, "fairness"),
                    "balance": select_balance(y_a, y_b, trees, scores, 10),
                    "greedy": greedy_subset(y_a, y_b, trees, 10),
                    "topf": select_topk_fairness(scores, 10)}
            fy_a, fy_b, ft = fresh_sample(rng, params, 1000, 1000)
            fmasks = tree_masks(ft)
            for name, sel in sels.items():
                acc, viol = subset_metrics_fast(y_a, y_b, masks, sel)
                facc, fviol = subset_metrics_fast(fy_a, fy_b, fmasks, sel)
                rows.setdefault(name, []).append((acc, viol, facc, fviol))
        for name, vals in rows.items():
            print(f"{n:>8}{name:<9}{fmt(mean([v[0] for v in vals])):>9}"
                  f"{fmt(mean([v[2] for v in vals])):>10}"
                  f"{fmt(mean([v[1] for v in vals])):>9}"
                  f"{fmt(mean([v[3] for v in vals])):>11}")
    print()


def table7_k_sweep():
    print("Table 7: sub-forest size k (T=50, n=100/group, bias_mean=0.3, "
          "30 instances)")
    print(f"{'k':>4}{'ff_acc':>9}{'ff_viol':>9}{'rand_viol':>10}")
    for k in (1, 3, 5, 10, 20, 35, 50):
        rng = random.Random(56)
        accs, viols, rand_viols = [], [], []
        for _ in range(30):
            y_a, y_b, trees, _ = generate_forest(rng, 50, 100, 100,
                                                 bias_mean=0.3)
            scores = tree_scores(y_a, y_b, trees)
            masks = tree_masks(trees)
            acc, viol = subset_metrics_fast(y_a, y_b, masks,
                                            select_fairfront(scores, k))
            accs.append(acc)
            viols.append(viol)
            rand_viols.append(random_subset_mean(
                y_a, y_b, trees, k, samples=40, rng=rng)[1])
        print(f"{k:>4}{fmt(mean(accs)):>9}{fmt(mean(viols)):>9}"
              f"{fmt(mean(rand_viols)):>10}")
    print()


def table8_within_front():
    print("Table 8: within-front rule and signed-balance variant "
          "(T=50, k=10, n=100/group, bias_mean=0.3, 40 instances)")
    print(f"{'rule':<12}{'acc':>9}{'viol':>9}")
    rng = random.Random(55)
    rows = {k: [] for k in ("accuracy", "fairness", "index", "balance")}
    for _ in range(40):
        y_a, y_b, trees, _ = generate_forest(rng, 50, 100, 100,
                                             bias_mean=0.3)
        scores = tree_scores(y_a, y_b, trees)
        masks = tree_masks(trees)
        for rule in ("accuracy", "fairness", "index"):
            rows[rule].append(subset_metrics_fast(
                y_a, y_b, masks, select_fairfront(scores, 10, rule)))
        rows["balance"].append(subset_metrics_fast(
            y_a, y_b, masks, select_balance(y_a, y_b, trees, scores, 10)))
    for rule, vals in rows.items():
        print(f"{rule:<12}{fmt(mean([v[0] for v in vals])):>9}"
              f"{fmt(mean([v[1] for v in vals])):>9}")
    print()


def table9_transfer():
    print("Table 9: measure transfer (T=50, k=10, n=100/group, "
          "bias_mean=0.3, 40 instances)")
    print(f"{'select':>7}{'evaluate':>9}{'ff_viol':>9}{'rand_viol':>10}")
    for sel_m, eval_m in (("dp", "dp"), ("dp", "eo"),
                          ("eo", "dp"), ("eo", "eo")):
        rng = random.Random(44)
        viols, rand_viols = [], []
        for _ in range(40):
            y_a, y_b, trees, _ = generate_forest(rng, 50, 100, 100,
                                                 bias_mean=0.3)
            scores = tree_scores(y_a, y_b, trees, sel_m)
            masks = tree_masks(trees)
            viols.append(subset_metrics_fast(
                y_a, y_b, masks, select_fairfront(scores, 10), eval_m)[1])
            rand_viols.append(random_subset_mean(
                y_a, y_b, trees, 10, eval_m, samples=40, rng=rng)[1])
        print(f"{sel_m:>7}{eval_m:>9}{fmt(mean(viols)):>9}"
              f"{fmt(mean(rand_viols)):>10}")
    print()


def table10_small_group_and_cost():
    print("Table 10a: small group B (T=50, k=10, n_a=100, bias_mean=0.3, "
          "40 instances)")
    print(f"{'n_b':>5}{'front0':>8}{'ff_viol':>9}{'rand_viol':>10}")
    for n_b in (10, 25, 50, 100, 400):
        rng = random.Random(77)
        f0, viols, rand_viols = [], [], []
        for _ in range(40):
            y_a, y_b, trees, _ = generate_forest(rng, 50, 100, n_b,
                                                 bias_mean=0.3)
            scores = tree_scores(y_a, y_b, trees)
            masks = tree_masks(trees)
            front = pareto_fronts(scores)
            f0.append(sum(1 for f in front if f == 0))
            viols.append(subset_metrics_fast(
                y_a, y_b, masks, select_fairfront(scores, 10))[1])
            rand_viols.append(random_subset_mean(
                y_a, y_b, trees, 10, samples=40, rng=rng)[1])
        print(f"{n_b:>5}{mean(f0):>8.2f}{fmt(mean(viols)):>9}"
              f"{fmt(mean(rand_viols)):>10}")
    print()
    print("Table 10b: cost -- scoring + fronts vs census oracle subsets")
    print(f"{'T':>5}{'k':>4}{'score+fronts (ms)':>19}{'C(T,k) subsets':>16}")
    for n_trees, k in ((50, 10), (100, 20), (200, 40), (500, 100)):
        rng = random.Random(7)
        y_a, y_b, trees, _ = generate_forest(rng, n_trees, 100, 100,
                                             bias_mean=0.3)
        start = time.perf_counter()
        scores = tree_scores(y_a, y_b, trees)
        pareto_fronts(scores)
        elapsed = (time.perf_counter() - start) * 1000
        print(f"{n_trees:>5}{k:>4}{elapsed:>19.1f}{comb(n_trees, k):>16.3e}")
    print()


if __name__ == "__main__":
    start = time.perf_counter()
    table1_regimes()
    table2_front_sizes()
    table3_oracle_gap()
    table4_oracle_composition()
    table5_lambda()
    table6_selection_bias()
    table7_k_sweep()
    table8_within_front()
    table9_transfer()
    table10_small_group_and_cost()
    print(f"total {time.perf_counter() - start:.1f}s")
