"""Exact small-scale laboratory for post-hoc Pareto selection of trees.

Model (the lab's own formalisation, inspired by the FairFront abstract,
arXiv:2612.41119; abstract only -- the original algorithm details, datasets
and experiments are not reproduced):

* A dataset has two groups A and B with binary labels.
* A trained forest is a list of trees; each tree is its realised prediction
  vector on the dataset, one tuple per group.
* A sub-forest predicts by majority vote; ties predict 0.
* Each tree is scored by (accuracy, fairness violation), both exact
  ``Fraction`` values.  The violation is either the demographic-parity gap
  |P(pred=1|A) - P(pred=1|B)| or the equal-opportunity gap
  |TPR_A - TPR_B|.
* FairFront-style selection sorts trees into Pareto fronts (nondominated
  sorting: higher accuracy, lower violation) and takes trees front by
  front.  Within a front the lab orders by accuracy descending, then
  violation ascending, then index -- the abstract does not specify the
  within-front rule, so this choice is the lab's and is varied in the
  benchmarks.
* Oracles enumerate every subset of a given size (census), so gaps between
  individual-tree Pareto optimality and subset Pareto optimality are exact.
"""

from fractions import Fraction
from itertools import combinations
import random


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def _rate(num, den):
    return Fraction(num, den) if den else Fraction(0)


def signed_gap(y_a, y_b, p_a, p_b, measure="dp"):
    """Signed fairness gap rate_A - rate_B as an exact Fraction.

    measure="dp": positive-prediction rates.
    measure="eo": true-positive rates (0 if a group has no positives).
    """
    if measure == "dp":
        return _rate(sum(p_a), len(p_a)) - _rate(sum(p_b), len(p_b))
    if measure == "eo":
        def tpr(y, p):
            pos = sum(y)
            tp = sum(1 for a, b in zip(y, p) if a == 1 and b == 1)
            return _rate(tp, pos)
        return tpr(y_a, p_a) - tpr(y_b, p_b)
    raise ValueError(measure)


def accuracy(y_a, y_b, p_a, p_b):
    correct = sum(1 for a, b in zip(y_a, p_a) if a == b)
    correct += sum(1 for a, b in zip(y_b, p_b) if a == b)
    return Fraction(correct, len(y_a) + len(y_b))


def metrics(y_a, y_b, p_a, p_b, measure="dp"):
    """(accuracy, violation) with violation = |signed gap|, exact."""
    return (accuracy(y_a, y_b, p_a, p_b),
            abs(signed_gap(y_a, y_b, p_a, p_b, measure)))


def tree_scores(y_a, y_b, trees, measure="dp"):
    return [metrics(y_a, y_b, t[0], t[1], measure) for t in trees]


def forest_predictions(trees, idx):
    """Majority vote of the selected trees; ties predict 0."""
    idx = list(idx)
    k = len(idx)
    out = []
    for g in range(2):
        n = len(trees[0][g])
        row = []
        for i in range(n):
            votes = 0
            for t in idx:
                votes += trees[t][g][i]
            row.append(1 if 2 * votes > k else 0)
        out.append(tuple(row))
    return out[0], out[1]


def subset_metrics(y_a, y_b, trees, idx, measure="dp"):
    p_a, p_b = forest_predictions(trees, idx)
    return metrics(y_a, y_b, p_a, p_b, measure)


def subset_signed_gap(y_a, y_b, trees, idx, measure="dp"):
    p_a, p_b = forest_predictions(trees, idx)
    return signed_gap(y_a, y_b, p_a, p_b, measure)


# --------------------------------------------------------------------------
# Pareto fronts and selection rules
# --------------------------------------------------------------------------

def dominates(s, t):
    """Score s dominates t: accuracy no worse, violation no worse, one strict."""
    return s[0] >= t[0] and s[1] <= t[1] and (s[0] > t[0] or s[1] < t[1])


def pareto_fronts(scores):
    """Nondominated sorting; returns the front index of every tree.

    Equal scores never dominate each other, so duplicates share a front.
    Front of a point = 1 + max front among its dominators (0 if none);
    computed with a Fenwick tree over compressed violations after sorting
    by accuracy descending, violation ascending.  Points with identical
    scores are queried as a group before any of them updates the tree.
    """
    order = sorted(range(len(scores)),
                   key=lambda i: (-scores[i][0], scores[i][1]))
    viols = sorted({s[1] for s in scores})
    rank = {v: i + 1 for i, v in enumerate(viols)}  # 1-based for Fenwick
    bit = [-1] * (len(viols) + 2)

    def query(r):
        best = -1
        while r > 0:
            best = max(best, bit[r])
            r -= r & -r
        return best

    def update(r, val):
        while r < len(bit):
            bit[r] = max(bit[r], val)
            r += r & -r

    front = [0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while (j < len(order)
               and scores[order[j]] == scores[order[i]]):
            j += 1
        # A dominator has accuracy >= and violation <= with one strict.
        # Earlier points in the sort have accuracy >=; among equal accuracy
        # only strictly smaller violation dominates, and the Fenwick prefix
        # up to this violation also contains equal-accuracy/equal-violation
        # points -- excluded by the group query -- and higher-accuracy
        # points with equal violation, which do dominate.  Equal accuracy
        # with smaller violation was processed in an earlier group.
        for t in range(i, j):
            idx = order[t]
            front[idx] = query(rank[scores[idx][1]]) + 1
        for t in range(i, j):
            idx = order[t]
            update(rank[scores[idx][1]], front[idx])
        i = j
    return front


def fairfront_order(scores, within="accuracy"):
    """Tree indices ordered front by front.

    within="accuracy": accuracy desc, violation asc (the lab default).
    within="fairness": violation asc, accuracy desc.
    within="index":    original index (arbitrary truncation).
    """
    front = pareto_fronts(scores)
    if within == "accuracy":
        key = lambda i: (front[i], -scores[i][0], scores[i][1], i)
    elif within == "fairness":
        key = lambda i: (front[i], scores[i][1], -scores[i][0], i)
    elif within == "index":
        key = lambda i: (front[i], i)
    else:
        raise ValueError(within)
    return sorted(range(len(scores)), key=key)


def select_fairfront(scores, k, within="accuracy"):
    return fairfront_order(scores, within)[:k]


def select_topk_accuracy(scores, k):
    return sorted(range(len(scores)),
                  key=lambda i: (-scores[i][0], scores[i][1], i))[:k]


def select_topk_fairness(scores, k):
    return sorted(range(len(scores)),
                  key=lambda i: (scores[i][1], -scores[i][0], i))[:k]


def select_scalar(scores, k, lam):
    """Top-k by the individual scalar score accuracy - lam * violation."""
    lam = Fraction(lam)
    return sorted(range(len(scores)),
                  key=lambda i: (-(scores[i][0] - lam * scores[i][1]), i))[:k]


def greedy_subset(y_a, y_b, trees, k, lam=1, measure="dp"):
    """Forward selection maximising the *forest* scalar score each step."""
    lam = Fraction(lam)
    masks = tree_masks(trees)
    chosen = []
    pool = list(range(len(trees)))
    while len(chosen) < k:
        best, best_val = None, None
        for t in pool:
            acc, viol = subset_metrics_fast(y_a, y_b, masks, chosen + [t], measure)
            val = acc - lam * viol
            if best_val is None or val > best_val:
                best, best_val = t, val
        chosen.append(best)
        pool.remove(best)
    return chosen


def select_balance(y_a, y_b, trees, scores, k, measure="dp", pool_factor=3):
    """Signed-gap balancing variant (the lab's, not FairFront).

    Take the first ``pool_factor * k`` trees in FairFront order as a pool,
    then greedily pick the tree whose signed gap best cancels the running
    signed sum.  Individual violation is unsigned, so FairFront cannot see
    that two individually unfair trees with opposite signed gaps cancel in
    the vote; this variant can.
    """
    order = fairfront_order(scores)
    signed = [signed_gap(y_a, y_b, t[0], t[1], measure) for t in trees]
    pool = order[:max(pool_factor * k, k + 5)]
    position = {t: i for i, t in enumerate(order)}
    chosen = []
    while len(chosen) < k and pool:
        cur = sum(signed[t] for t in chosen)
        nxt = min(pool, key=lambda t: (abs(cur + signed[t]), position[t]))
        chosen.append(nxt)
        pool.remove(nxt)
    return chosen


# --------------------------------------------------------------------------
# Oracles (census over subsets)
# --------------------------------------------------------------------------

def all_subset_metrics(y_a, y_b, trees, k, measure="dp"):
    """Dict subset tuple -> (accuracy, violation) for every k-subset."""
    masks = tree_masks(trees)
    return {c: subset_metrics_fast(y_a, y_b, masks, c, measure)
            for c in combinations(range(len(trees)), k)}


def oracle_best(y_a, y_b, trees, k, lam=1, measure="dp"):
    """Best k-subset by accuracy - lam * violation; returns (subset, value)."""
    lam = Fraction(lam)
    best, best_val = None, None
    for c, (acc, viol) in all_subset_metrics(y_a, y_b, trees, k, measure).items():
        val = acc - lam * viol
        if best_val is None or val > best_val:
            best, best_val = c, val
    return best, best_val


def nondominated_points(points):
    """Pareto frontier of (accuracy, violation) points, accuracy ascending."""
    pts = sorted(set(points))
    front = []
    best_viol = None
    for acc, viol in sorted(pts, key=lambda p: (-p[0], p[1])):
        if best_viol is None or viol < best_viol:
            front.append((acc, viol))
            best_viol = viol
    return sorted(front)


def hypervolume(points, ref_acc=Fraction(0), ref_viol=Fraction(1)):
    """Area dominated by the frontier w.r.t. (ref_acc, ref_viol).

    Accuracy is maximised, violation minimised; the reference point is the
    worst corner.  Exact Fraction arithmetic.
    """
    front = nondominated_points(points)
    area = Fraction(0)
    prev_acc = ref_acc
    for acc, viol in front:
        if acc > prev_acc and viol < ref_viol:
            area += (acc - prev_acc) * (ref_viol - viol)
            prev_acc = acc
    return area


def random_subset_mean(y_a, y_b, trees, k, measure="dp", samples=None, rng=None):
    """Mean (accuracy, violation) of a uniform random k-subset.

    Exact census mean when samples is None; otherwise Monte Carlo.
    """
    if samples is None:
        vals = list(all_subset_metrics(y_a, y_b, trees, k, measure).values())
    else:
        rng = rng or random.Random(0)
        masks = tree_masks(trees)
        vals = [subset_metrics_fast(y_a, y_b, masks,
                                     rng.sample(range(len(trees)), k), measure)
                for _ in range(samples)]
    n = len(vals)
    return (sum(v[0] for v in vals) / n, sum(v[1] for v in vals) / n)


# --------------------------------------------------------------------------
# Synthetic forests
# --------------------------------------------------------------------------

def generate_forest(rng, n_trees, n_a, n_b, separation=1.4, tree_noise=1.0,
                    tau_sd=0.3, bias_mean=0.0, bias_sd=0.25, base_rate=0.5,
                    clone_frac=0.0):
    """Generate labels, tree prediction tables and tree parameters.

    Latent-score model: individual i has score x_i ~ N(+d/2, 1) if y=1 and
    N(-d/2, 1) if y=0, shared across trees (this correlates tree errors the
    way shared training data does).  Tree t predicts 1 iff
    x_i + eps_it > tau_t + bias_t * [group B], with eps ~ N(0, tree_noise),
    threshold tau_t ~ N(0, tau_sd) and group-B threshold shift
    bias_t ~ N(bias_mean, bias_sd).  With clone_frac > 0, that fraction of
    trees are exact copies of earlier trees.

    Returns (y_a, y_b, trees, params) with params = [(tau, bias), ...].
    """
    def draw(n):
        y = tuple(1 if rng.random() < base_rate else 0 for _ in range(n))
        x = [rng.gauss(separation / 2 if label else -separation / 2, 1.0)
             for label in y]
        return y, x

    y_a, x_a = draw(n_a)
    y_b, x_b = draw(n_b)
    trees, params = [], []
    for _ in range(n_trees):
        if trees and rng.random() < clone_frac:
            src = rng.randrange(len(trees))
            trees.append(trees[src])
            params.append(params[src])
            continue
        tau = rng.gauss(0.0, tau_sd)
        bias = rng.gauss(bias_mean, bias_sd)
        rows = []
        for g, x in enumerate((x_a, x_b)):
            cut = tau + (bias if g == 1 else 0.0)
            rows.append(tuple(
                1 if xi + rng.gauss(0.0, tree_noise) > cut else 0
                for xi in x))
        trees.append((rows[0], rows[1]))
        params.append((tau, bias))
    return y_a, y_b, trees, params


def fresh_sample(rng, params, n_a, n_b, separation=1.4, tree_noise=1.0,
                 base_rate=0.5):
    """New labels/scores and predictions for the same tree parameters.

    Used to measure selection bias: select on one sample, evaluate the
    chosen trees on a fresh sample from the same parameters.
    """
    def draw(n):
        y = tuple(1 if rng.random() < base_rate else 0 for _ in range(n))
        x = [rng.gauss(separation / 2 if label else -separation / 2, 1.0)
             for label in y]
        return y, x

    y_a, x_a = draw(n_a)
    y_b, x_b = draw(n_b)
    trees = []
    for tau, bias in params:
        rows = []
        for g, x in enumerate((x_a, x_b)):
            cut = tau + (bias if g == 1 else 0.0)
            rows.append(tuple(
                1 if xi + rng.gauss(0.0, tree_noise) > cut else 0
                for xi in x))
        trees.append((rows[0], rows[1]))
    return y_a, y_b, trees


# --------------------------------------------------------------------------
# Fast bitmask path (verified against the naive path in the tests)
# --------------------------------------------------------------------------

def tree_masks(trees):
    """Per-group prediction bitmasks: bit i = prediction for individual i."""
    masks = []
    for g in range(2):
        row = []
        for t in trees:
            m = 0
            for i, p in enumerate(t[g]):
                if p:
                    m |= 1 << i
            row.append(m)
        masks.append(row)
    return masks[0], masks[1]


def majority_mask(masks, idx, n):
    """Bitmask of majority-vote predictions (ties -> 0) via bit-sliced adds."""
    counters = []  # counters[j] = bit j of the per-individual vote count
    for t in idx:
        carry = masks[t]
        j = 0
        while carry:
            if j == len(counters):
                counters.append(0)
            counters[j], carry = counters[j] ^ carry, counters[j] & carry
            j += 1
    k = len(list(idx))
    threshold = k // 2 + 1  # votes >= threshold  <=>  strict majority
    full = (1 << n) - 1
    greater = 0
    equal = full
    top = max(len(counters), threshold.bit_length())
    for j in range(top - 1, -1, -1):
        bit = counters[j] if j < len(counters) else 0
        if (threshold >> j) & 1:
            equal &= bit
        else:
            greater |= equal & bit
            equal &= ~bit & full
    return (greater | equal) & full


def _label_mask(y):
    m = 0
    for i, v in enumerate(y):
        if v:
            m |= 1 << i
    return m


def metrics_from_masks(y_a, y_b, pm_a, pm_b, measure="dp"):
    """(accuracy, violation) from prediction masks; exact Fractions."""
    correct = 0
    for y, pm in ((y_a, pm_a), (y_b, pm_b)):
        full = (1 << len(y)) - 1
        correct += (full ^ (pm ^ _label_mask(y))).bit_count()
    acc = Fraction(correct, len(y_a) + len(y_b))
    if measure == "dp":
        gap = (Fraction(pm_a.bit_count(), len(y_a))
               - Fraction(pm_b.bit_count(), len(y_b)))
    elif measure == "eo":
        def tpr(y, pm):
            pos = _label_mask(y)
            return _rate((pm & pos).bit_count(), pos.bit_count())
        gap = tpr(y_a, pm_a) - tpr(y_b, pm_b)
    else:
        raise ValueError(measure)
    return acc, abs(gap)


def subset_metrics_fast(y_a, y_b, masks, idx, measure="dp"):
    idx = list(idx)
    pm_a = majority_mask(masks[0], idx, len(y_a))
    pm_b = majority_mask(masks[1], idx, len(y_b))
    return metrics_from_masks(y_a, y_b, pm_a, pm_b, measure)
