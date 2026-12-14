"""Reference implementation of the methods in "Vector length shifts MTEB classification
rankings under a fixed-penalty probe".

Every function corresponds to a numbered equation or a named procedure in the paper.
Settings that affect reported results are module constants or arguments: the probe penalty
and iteration cap, the number of training draws and their seed, the length tolerance that
decides whether a model is unit length in practice, the reproduction tolerance, the bootstrap
size and seed, and the thresholds that classify the ranking effect.

Map from the paper to this module

    few-shot training draws (Sec. 3.1) ........ undersample_draws
    official probe (Eq. 1) .................... fit_probe, probe_scores
    rescaling identity (Eq. 2) ................ rescale_penalty
    native and unit-length footings (Eq. 3) ... native, to_unit, scaled_unit
    standardised probe (Sec. 4.3) ............. fit_standardised_probe
    task score over draws ..................... task_score
    measured length check (Sec. 5.3) .......... mean_norm, is_unit_length
    reproduction check (Sec. 6.1) ............. reproduction_share
    delta correction (Eq. 4) .................. delta_corrected
    seven-task ranking ........................ task_mean, ranks
    Kendall's tau_b, discordant pairs (Eq. 5) . kendall_tau_b, discordant_pairs
    own-score movers and passed models ........ movers
    stability of swaps under resampling ....... bootstrap_mean_change, robust_swaps
    per-task tests (Sec. 5.4) ................. wilcoxon_holm, rank_biserial, holm
    effect classes of the dated plan .......... classify_effect
    scale sweep (Sec. 6.2) .................... scale_sweep
"""

import numpy as np
from scipy.stats import kendalltau, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

__all__ = [
    "PROBE_C", "PROBE_MAX_ITER", "DRAW_SEED", "N_EXPERIMENTS", "UNIT_TOL", "REPRO_TOL",
    "BOOT_B", "BOOT_SEED", "TAU_ABSENT", "TAU_WEAK", "MIN_OWN_MOVERS", "SWEEP_SCALES",
    "undersample_draws", "fit_probe", "fit_standardised_probe", "probe_scores",
    "rescale_penalty", "native", "to_unit", "scaled_unit", "task_score", "mean_norm",
    "is_unit_length", "reproduction_share", "delta_corrected", "task_mean", "ranks",
    "kendall_tau_b", "discordant_pairs", "movers", "bootstrap_mean_change",
    "robust_swaps", "holm", "wilcoxon_holm", "rank_biserial", "classify_effect",
    "scale_sweep",
]

# Settings (the benchmark's protocol and the study's analysis choices)
PROBE_C = 1.0            # inverse l2 penalty of the official probe
PROBE_MAX_ITER = 100     # L-BFGS iteration cap of the official probe
DRAW_SEED = 42           # seed of the training draws (same texts for every model)
N_EXPERIMENTS = 10       # training draws per task
UNIT_TOL = 0.01          # |mean length - 1| below this counts as unit length in practice
REPRO_TOL = 0.005        # a re-scored native score reproduces the official one within half a point
BOOT_B = 2000            # bootstrap resamples for the stability of swaps
BOOT_SEED = 0
TAU_ABSENT = 0.99        # effect absent if tau_b >= 0.99 (with the other two conditions)
TAU_WEAK = 0.97          # weak if 0.97 <= tau_b < 0.99
MIN_OWN_MOVERS = 5       # effect absent needs fewer than this many own-score movers
SWEEP_SCALES = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)


# ---------------------------------------------------------------- probe protocol

def undersample_draws(labels, k, n_experiments=N_EXPERIMENTS, seed=DRAW_SEED):
    """Training draws of the benchmark (Sec. 3.1).

    Before each draw the previous permutation of the training indices is shuffled again with a
    fresh RandomState(seed), and the first k examples of each label in that order are kept.
    The draws are therefore identical for every model. Returns a list of index lists.
    """
    labels = list(labels)
    perm, out = list(range(len(labels))), []
    target = len(set(labels)) * k
    for _ in range(n_experiments):
        np.random.RandomState(seed).shuffle(perm)
        count, sel = {}, []
        for i in perm:
            if count.get(labels[i], 0) < k:
                sel.append(i)
                count[labels[i]] = count.get(labels[i], 0) + 1
                if len(sel) == target:
                    break
        out.append(sel)
    return out


def fit_probe(X, y, C=PROBE_C, max_iter=PROBE_MAX_ITER, tol=1e-4):
    """Official probe (Eq. 1): multinomial logistic regression with a fixed l2 penalty on the raw
    vectors, intercept not penalised, L-BFGS stopped after max_iter iterations or at the solver
    tolerance tol (scikit-learn's default, as in the benchmark)."""
    return LogisticRegression(C=C, max_iter=max_iter, tol=tol).fit(X, y)


def fit_standardised_probe(X, y, C=PROBE_C, max_iter=PROBE_MAX_ITER):
    """Standardised probe (Sec. 4.3): per-dimension mean and standard deviation are fitted on the
    training draw, then the official probe is fitted on the standardised features. Multiplying all
    vectors by a constant leaves the standardised features, and hence the fit, unchanged."""
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=max_iter)).fit(X, y)


def probe_scores(clf, X):
    """Decision scores of a fitted probe, used to compare two fits."""
    return clf.decision_function(X)


def rescale_penalty(c, C=PROBE_C):
    """Eq. 2: fitting on c*x with penalty C has the same minimiser (up to the weight rescaling
    V = cW) as fitting on x with penalty c**2 * C."""
    return C * c ** 2


# ---------------------------------------------------------------- footings

def native(X):
    """Native footing: the vectors as the model returns them (the official protocol)."""
    return X


def to_unit(X):
    """Common footing (Eq. 3): each vector divided by its Euclidean length. Computed in float64; the
    benchmark passes float32 vectors to the probe, which changes scores only at rounding level."""
    X = np.asarray(X, dtype=float)
    return X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-12, None)


def scaled_unit(X, c):
    """Unit-length vectors multiplied by one common factor c (alternative footings, scale sweep)."""
    return c * to_unit(X)


def task_score(X_train, y_train, X_test, y_test, k, transform=native, probe=fit_probe,
               n_experiments=N_EXPERIMENTS, seed=DRAW_SEED):
    """Task score: mean test accuracy of the probe over the training draws.

    transform is applied to the training and test vectors alike. Returns (mean, per-draw array).
    """
    y_test = np.asarray(y_test)
    accs = []
    for sel in undersample_draws(y_train, k, n_experiments, seed):
        clf = probe(transform(X_train[sel]), np.asarray(y_train)[sel])
        accs.append(float((clf.predict(transform(X_test)) == y_test).mean()))
    return float(np.mean(accs)), np.array(accs)


def mean_norm(X):
    """Mean Euclidean length of a model's vectors."""
    return float(np.linalg.norm(np.asarray(X, dtype=float), axis=1).mean())


def is_unit_length(norm, tol=UNIT_TOL):
    """Measured check of the normalisation audit: a model whose vectors have mean length within tol
    of 1 is treated as normalised and keeps its official score."""
    return abs(norm - 1.0) < tol


def reproduction_share(native_scores, official_scores, tol=REPRO_TOL):
    """Share of model-task cells whose re-scored native score is within tol of the official one
    (scores as fractions, so tol=0.005 is half a percentage point)."""
    d = np.abs(np.asarray(native_scores, float) - np.asarray(official_scores, float))
    return float((d <= tol).mean())


# ---------------------------------------------------------------- ranking

def delta_corrected(official, unit, native_):
    """Eq. 4: s* = s_off + (s_unit - s_nat). Exact when the native re-score reproduces the official
    score; otherwise it assumes that the difference adds to the effect of rescaling."""
    return np.asarray(official, float) + (np.asarray(unit, float) - np.asarray(native_, float))


def task_mean(scores):
    """Classification score of each model: mean over tasks of a (models x tasks) array."""
    return np.asarray(scores, float).mean(axis=1)


def ranks(score):
    """Rank 1 = best; tied scores share the lowest rank (method 'min')."""
    s = np.asarray(score, float)
    return np.array([1 + int((s > v).sum()) for v in s])


def kendall_tau_b(a, b):
    """Kendall's tau_b between two score vectors over the same models."""
    return float(kendalltau(a, b, variant="b").statistic)


def discordant_pairs(a, b):
    """Eq. 5: index pairs (i, j), i < j, whose order differs between score vectors a and b.
    Ties in either vector do not count as discordant."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    sa = np.sign(a[:, None] - a[None, :])
    sb = np.sign(b[:, None] - b[None, :])
    i, j = np.triu_indices(len(a), 1)
    d = (sa[i, j] * sb[i, j]) < 0
    return list(zip(i[d].tolist(), j[d].tolist()))


def movers(official, common, rescored):
    """Split of rank changes into models that move through their own score and models that are
    only passed. rescored is a boolean mask; returns (n_own, n_passed)."""
    dr = ranks(official) - ranks(common)
    rescored = np.asarray(rescored, bool)
    own = int(((dr != 0) & rescored & (np.asarray(common) != np.asarray(official))).sum())
    passed = int(((dr != 0) & ~rescored).sum())
    return own, passed


def bootstrap_mean_change(unit_per_draw, native_per_draw, n_tasks, B=BOOT_B, rng=None):
    """Bootstrap distribution of one model's change in the task mean.

    unit_per_draw and native_per_draw are lists (one entry per re-scored task) of per-draw
    accuracies. The per-draw differences are resampled with replacement within each task; tasks
    that were not re-scored contribute zero, and the sum is divided by n_tasks. Official scores
    and test sets are held fixed, so the interval reflects draw-to-draw variation only.

    rng is one numpy Generator shared by all models; the study creates default_rng(BOOT_SEED) once
    and passes it to the models in sorted order of model name, tasks in benchmark order, so each
    model's draws are resampled independently of the others. Without rng a fresh
    default_rng(BOOT_SEED) is used.
    """
    rng = np.random.default_rng(BOOT_SEED) if rng is None else rng
    acc = np.zeros(B)
    for u, n in zip(unit_per_draw, native_per_draw):
        d = np.asarray(u, float) - np.asarray(n, float)
        k = rng.integers(0, len(d), size=(B, len(d)))
        acc += d[k].mean(axis=1)
    return acc / n_tasks


def robust_swaps(official, pairs, boot):
    """Number of swapped pairs that are stable under resampling: the 95% percentile interval of the
    new gap (official gap plus the bootstrap changes of both models) excludes zero on the side
    opposite to the official order. boot maps a model index to its bootstrap array; models that
    were not re-scored have no entry and contribute zero."""
    official = np.asarray(official, float)
    B = len(next(iter(boot.values()))) if boot else 1
    zero = np.zeros(B)
    n = 0
    for a, b in pairs:
        gap = official[a] - official[b]
        lo, hi = np.percentile(gap + boot.get(a, zero) - boot.get(b, zero), [2.5, 97.5])
        if (gap > 0 and hi < 0) or (gap < 0 and lo > 0):
            n += 1
    return n


# ---------------------------------------------------------------- tests and thresholds

def holm(pvalues):
    """Holm step-down adjustment; returns adjusted p-values in the input order."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, p[idx] * (len(p) - rank)))
        adj[idx] = running
    return adj


def rank_biserial(diff):
    """Matched-pairs rank-biserial correlation of paired differences (zeros dropped)."""
    d = np.asarray(diff, float)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = np.argsort(np.argsort(np.abs(d))) + 1.0
    # average ranks for ties in |d|
    absd = np.abs(d)
    for v in np.unique(absd):
        m = absd == v
        r[m] = r[m].mean()
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def wilcoxon_holm(diffs_by_task):
    """Per-task Wilcoxon signed-rank test of unit minus native across models, Holm-corrected over
    tasks. diffs_by_task maps a task name to a 1-D array of differences (the study has at least
    six models per task and no all-zero task). Models of one family are treated as independent,
    so the p-values are descriptive."""
    names = list(diffs_by_task)
    p = [wilcoxon(diffs_by_task[t]).pvalue for t in names]
    adj = holm(p)
    return {t: {"median": float(np.median(diffs_by_task[t])), "p": float(pi), "p_holm": float(pa),
                "r": rank_biserial(diffs_by_task[t])} for t, pi, pa in zip(names, p, adj)}


def classify_effect(tau_b, n_own_movers, n_robust):
    """Effect classes of the dated plan: absent if tau_b >= 0.99, fewer than five own-score movers
    and no stable swap; weak if 0.97 <= tau_b < 0.99; present otherwise. (The plan also calls an
    effect weak when the changes are confined to the lower half of the ranking. A tau_b of 0.99 or
    more with five or more own-score movers or a stable swap is not named by the plan and is returned
    as "weak".)"""
    if tau_b >= TAU_ABSENT and n_own_movers < MIN_OWN_MOVERS and n_robust == 0:
        return "absent"
    if tau_b >= TAU_WEAK:
        return "weak"
    return "present"


def scale_sweep(X_train, y_train, X_test, y_test, k, scales=SWEEP_SCALES, probe=fit_probe):
    """Scale sweep (Sec. 6.2): task score of unit-length vectors multiplied by each factor, as
    {scale: mean accuracy}. The per-text lengths are equal at every scale, so only the global
    scale changes."""
    return {c: task_score(X_train, y_train, X_test, y_test, k,
                          transform=(lambda Z, c=c: scaled_unit(Z, c)), probe=probe)[0]
            for c in scales}
