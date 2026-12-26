import random
import unittest
from fractions import Fraction
from itertools import combinations

from fairfront.core import (
    accuracy, all_subset_metrics, dominates, forest_predictions,
    fresh_sample, generate_forest, greedy_subset, hypervolume, majority_mask,
    metrics, nondominated_points, oracle_best, pareto_fronts,
    random_subset_mean, select_balance, select_fairfront, select_scalar,
    select_topk_accuracy, select_topk_fairness, signed_gap, subset_metrics,
    subset_metrics_fast, subset_signed_gap, tree_masks, tree_scores,
)


def naive_fronts(scores):
    remaining = set(range(len(scores)))
    front = [None] * len(scores)
    f = 0
    while remaining:
        nd = [i for i in remaining
              if not any(dominates(scores[j], scores[i])
                         for j in remaining if j != i)]
        for i in nd:
            front[i] = f
            remaining.discard(i)
        f += 1
    return front


class TestMetrics(unittest.TestCase):
    def test_accuracy_exact(self):
        self.assertEqual(
            accuracy((1, 0, 1), (0, 0), (1, 1, 1), (0, 1)),
            Fraction(3, 5))

    def test_signed_gap_dp_and_eo(self):
        y_a, y_b = (1, 1, 0, 0), (1, 0, 0, 0)
        p_a, p_b = (1, 0, 1, 0), (0, 1, 0, 0)
        self.assertEqual(signed_gap(y_a, y_b, p_a, p_b, "dp"),
                         Fraction(1, 2) - Fraction(1, 4))
        # TPR_A = 1/2, TPR_B = 0/1
        self.assertEqual(signed_gap(y_a, y_b, p_a, p_b, "eo"), Fraction(1, 2))

    def test_metrics_violation_is_absolute(self):
        acc, viol = metrics((0, 0), (0, 0), (0, 0), (1, 1))
        self.assertEqual((acc, viol), (Fraction(1, 2), Fraction(1)))

    def test_majority_tie_predicts_zero(self):
        trees = [((1, 0), (1, 1)), ((0, 1), (1, 0))]
        p_a, p_b = forest_predictions(trees, [0, 1])
        self.assertEqual(p_a, (0, 0))
        self.assertEqual(p_b, (1, 0))


class TestConstructedExamples(unittest.TestCase):
    def test_individually_fair_majority_unfair(self):
        # Every tree has violation exactly 0, yet the majority vote has
        # violation 1/2: vote concentration differs between groups.
        y = (0, 0, 0, 0)
        trees = [((1, 1, 0, 0), (1, 1, 0, 0)),
                 ((1, 0, 1, 0), (1, 0, 1, 0)),
                 ((0, 1, 1, 0), (1, 0, 0, 1))]
        for _, viol in tree_scores(y, y, trees):
            self.assertEqual(viol, 0)
        self.assertEqual(subset_signed_gap(y, y, trees, [0, 1, 2]),
                         Fraction(1, 2))

    def test_opposite_bias_cancels(self):
        # Signed gaps +1/2, +1/2, -1/2: every tree is individually unfair,
        # the majority vote is exactly fair.
        y = (0, 0, 0, 0)
        trees = [((1, 1, 1, 0), (1, 0, 0, 0)),
                 ((1, 1, 0, 1), (0, 1, 0, 0)),
                 ((1, 0, 0, 0), (1, 1, 1, 0))]
        signed = [signed_gap(y, y, t[0], t[1]) for t in trees]
        self.assertEqual(signed,
                         [Fraction(1, 2), Fraction(1, 2), Fraction(-1, 2)])
        self.assertEqual(subset_metrics(y, y, trees, [0, 1, 2])[1], 0)

    def test_duplicate_front_tree_wastes_slot(self):
        # Tree 0 is on front 0 and tree 1 is its exact duplicate; tree 2 is
        # dominated individually but complementary.  {0, 2} beats {0, 1}
        # under accuracy - violation even though FairFront order puts the
        # duplicate first.
        y_a = (0, 1, 1, 0, 0, 1, 1, 0)
        y_b = (1, 1, 1, 1, 1, 0, 0, 1)
        t0 = ((0, 1, 1, 1, 1, 1, 1, 0), (1, 1, 0, 1, 0, 0, 0, 1))
        t2 = ((0, 1, 0, 0, 0, 0, 1, 0), (1, 1, 0, 0, 1, 0, 1, 0))
        trees = [t0, t0, t2]
        scores = tree_scores(y_a, y_b, trees)
        front = pareto_fronts(scores)
        self.assertEqual(front[0], front[1])
        dup = subset_metrics(y_a, y_b, trees, [0, 1])
        comp = subset_metrics(y_a, y_b, trees, [0, 2])
        self.assertGreater(comp[0] - comp[1], dup[0] - dup[1])


class TestFrontsAndSelection(unittest.TestCase):
    def test_fronts_match_naive_on_tie_heavy_scores(self):
        rng = random.Random(3)
        for _ in range(300):
            scores = [(Fraction(rng.randrange(6), 5),
                       Fraction(rng.randrange(6), 5))
                      for _ in range(rng.randrange(1, 30))]
            self.assertEqual(pareto_fronts(scores), naive_fronts(scores))

    def test_equal_scores_share_front(self):
        scores = [(Fraction(4, 5), Fraction(1, 10))] * 3
        self.assertEqual(pareto_fronts(scores), [0, 0, 0])

    def test_dominates_strictness(self):
        a = (Fraction(4, 5), Fraction(1, 10))
        self.assertFalse(dominates(a, a))
        self.assertTrue(dominates(a, (Fraction(4, 5), Fraction(1, 5))))
        self.assertTrue(dominates(a, (Fraction(3, 5), Fraction(1, 10))))
        self.assertFalse(dominates(a, (Fraction(9, 10), Fraction(1, 5))))

    def test_selection_sizes_and_membership(self):
        rng = random.Random(5)
        y_a, y_b, trees, _ = generate_forest(rng, 30, 40, 40)
        scores = tree_scores(y_a, y_b, trees)
        for sel in (select_fairfront(scores, 7),
                    select_fairfront(scores, 7, "fairness"),
                    select_fairfront(scores, 7, "index"),
                    select_topk_accuracy(scores, 7),
                    select_topk_fairness(scores, 7),
                    select_scalar(scores, 7, 1),
                    select_balance(y_a, y_b, trees, scores, 7),
                    greedy_subset(y_a, y_b, trees, 7)):
            self.assertEqual(len(sel), 7)
            self.assertEqual(len(set(sel)), 7)

    def test_fairfront_takes_front_zero_first(self):
        rng = random.Random(6)
        y_a, y_b, trees, _ = generate_forest(rng, 40, 50, 50)
        scores = tree_scores(y_a, y_b, trees)
        front = pareto_fronts(scores)
        n_front0 = sum(1 for f in front if f == 0)
        sel = select_fairfront(scores, n_front0)
        self.assertTrue(all(front[t] == 0 for t in sel))


class TestOracles(unittest.TestCase):
    def test_oracle_best_matches_brute_force(self):
        rng = random.Random(7)
        y_a, y_b, trees, _ = generate_forest(rng, 12, 30, 30, bias_mean=0.3)
        best, val = oracle_best(y_a, y_b, trees, 4, lam=2)
        brute = max(
            (lambda av: av[0] - 2 * av[1])(
                subset_metrics(y_a, y_b, trees, c))
            for c in combinations(range(12), 4))
        self.assertEqual(val, brute)
        acc, viol = subset_metrics(y_a, y_b, trees, best)
        self.assertEqual(acc - 2 * viol, val)

    def test_greedy_never_beats_oracle(self):
        rng = random.Random(8)
        for _ in range(10):
            y_a, y_b, trees, _ = generate_forest(rng, 14, 40, 40,
                                                 bias_mean=0.3)
            _, val = oracle_best(y_a, y_b, trees, 5, lam=1)
            acc, viol = subset_metrics(
                y_a, y_b, trees, greedy_subset(y_a, y_b, trees, 5))
            self.assertLessEqual(acc - viol, val)

    def test_random_subset_mean_exact_census(self):
        rng = random.Random(9)
        y_a, y_b, trees, _ = generate_forest(rng, 10, 25, 25)
        mean_acc, mean_viol = random_subset_mean(y_a, y_b, trees, 3)
        vals = list(all_subset_metrics(y_a, y_b, trees, 3).values())
        self.assertEqual(mean_acc, sum(v[0] for v in vals) / len(vals))
        self.assertEqual(mean_viol, sum(v[1] for v in vals) / len(vals))

    def test_hypervolume_exact(self):
        pts = [(Fraction(1, 2), Fraction(1, 4)),
               (Fraction(3, 4), Fraction(1, 2)),
               (Fraction(3, 4), Fraction(3, 4))]  # dominated
        self.assertEqual(nondominated_points(pts),
                         [(Fraction(1, 2), Fraction(1, 4)),
                          (Fraction(3, 4), Fraction(1, 2))])
        # 1/2 * 3/4 + 1/4 * 1/2
        self.assertEqual(hypervolume(pts), Fraction(1, 2))


class TestFastPath(unittest.TestCase):
    def test_fast_matches_naive(self):
        rng = random.Random(10)
        for _ in range(60):
            y_a, y_b, trees, _ = generate_forest(rng, 17, 37, 29,
                                                 bias_mean=0.3)
            masks = tree_masks(trees)
            for k in (1, 2, 3, 5, 10, 16, 17):
                idx = rng.sample(range(17), k)
                for measure in ("dp", "eo"):
                    self.assertEqual(
                        subset_metrics(y_a, y_b, trees, idx, measure),
                        subset_metrics_fast(y_a, y_b, masks, idx, measure))

    def test_majority_mask_ties(self):
        # Two trees, votes (1,0) and (0,1): both tie -> 0.
        self.assertEqual(majority_mask([0b01, 0b10], [0, 1], 2), 0)
        self.assertEqual(majority_mask([0b01, 0b01, 0b10], [0, 1, 2], 2),
                         0b01)


class TestGeneration(unittest.TestCase):
    def test_shapes_and_determinism(self):
        a = generate_forest(random.Random(42), 20, 30, 25)
        b = generate_forest(random.Random(42), 20, 30, 25)
        self.assertEqual(a, b)
        y_a, y_b, trees, params = a
        self.assertEqual((len(y_a), len(y_b), len(trees), len(params)),
                         (30, 25, 20, 20))
        for t in trees:
            self.assertEqual((len(t[0]), len(t[1])), (30, 25))

    def test_clones_are_exact_copies(self):
        _, _, trees, _ = generate_forest(random.Random(1), 30, 20, 20,
                                         clone_frac=0.9)
        self.assertLess(len(set(trees)), 30)

    def test_fresh_sample_same_parameters(self):
        rng = random.Random(2)
        _, _, _, params = generate_forest(rng, 15, 20, 20)
        y_a, y_b, trees = fresh_sample(rng, params, 33, 31)
        self.assertEqual((len(y_a), len(y_b), len(trees)), (33, 31, 15))

    def test_systematic_bias_shifts_group_b(self):
        # With a large positive bias_mean, group B is predicted positive
        # far less often (higher threshold), so the signed gap is positive.
        rng = random.Random(4)
        y_a, y_b, trees, _ = generate_forest(rng, 50, 400, 400,
                                             bias_mean=1.0, bias_sd=0.1)
        acc, viol = subset_metrics(y_a, y_b, trees, list(range(50)))
        self.assertGreater(viol, Fraction(1, 5))
        self.assertGreater(subset_signed_gap(y_a, y_b, trees,
                                             list(range(50))), 0)


if __name__ == "__main__":
    unittest.main()
