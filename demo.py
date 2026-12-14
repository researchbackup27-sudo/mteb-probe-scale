"""End-to-end demonstration of the methods on synthetic embeddings.

Needs no MTEB data and downloads nothing. A population of synthetic "models" encodes two
classification tasks: one with many classes and eight examples per class, one with three classes
and 32 examples per class. Every model has its own output length and a shared common component;
half of them normalise their vectors. The demo runs the probe protocol, the unit-length footing,
the delta correction, the ranking statistics, the stability of swaps, the per-task tests, the scale
sweep and the standardised probe, then checks the implementation: closed forms against loops, scipy
or a worked example, the rescaling identity with a negative control, and the invariance of the
standardised probe.
Runs on a laptop CPU in well under a minute. Every number printed comes from real fits.

  [1/6] official and unit-length scores
  [2/6] ranking at the common footing
  [3/6] stability of swaps and per-task tests
  [4/6] scale sweep on one model
  [5/6] standardised probe
  [6/6] implementation checks
"""

import itertools
import warnings

import numpy as np
from scipy.stats import rankdata

import mteb_probe_scale as m

warnings.filterwarnings("ignore")
SEED = 7
N_MODELS = 24
DIM = 48
TASKS = {"many_class": dict(n_classes=20, k=8, n_train=600, n_test=400),
         "three_class": dict(n_classes=3, k=32, n_train=600, n_test=400)}


def make_task(rng, n_classes, n_train, n_test, **_):
    """Class labels and class directions shared by all models of the population."""
    centres = rng.normal(size=(n_classes, DIM))
    y_tr = rng.integers(0, n_classes, n_train)
    y_te = rng.integers(0, n_classes, n_test)
    return centres, y_tr, y_te


def encode(rng, centres, y, length, common, normalise):
    """One model's vectors: class direction + a large common component + noise, at the model's length."""
    x = centres[y] * 0.35 + common + rng.normal(size=(len(y), DIM))
    x = length * x / np.linalg.norm(x, axis=1, keepdims=True).mean()
    return m.to_unit(x) if normalise else x


def main():
    rng = np.random.default_rng(SEED)
    tasks = {name: make_task(rng, **cfg) for name, cfg in TASKS.items()}
    lengths = np.exp(rng.uniform(np.log(2.0), np.log(150.0), N_MODELS))
    normalise = np.arange(N_MODELS) % 2 == 0
    commons = rng.normal(size=(N_MODELS, DIM)) * rng.uniform(1.0, 4.0, (N_MODELS, 1))

    print("[1/6] Official and unit-length scores")
    vecs, official, native_, unit_, per_draw = {}, np.zeros((N_MODELS, 2)), np.zeros((N_MODELS, 2)), np.zeros((N_MODELS, 2)), {}
    for i in range(N_MODELS):
        for j, (name, (centres, y_tr, y_te)) in enumerate(tasks.items()):
            Xtr = encode(rng, centres, y_tr, lengths[i], commons[i], normalise[i])
            Xte = encode(rng, centres, y_te, lengths[i], commons[i], normalise[i])
            vecs[i, name] = (Xtr, y_tr, Xte, y_te)
            k = TASKS[name]["k"]
            native_[i, j], dn = m.task_score(Xtr, y_tr, Xte, y_te, k)
            unit_[i, j], du = m.task_score(Xtr, y_tr, Xte, y_te, k, transform=m.to_unit)
            per_draw[i, name] = (du, dn)
    # official scores: the native score, with a small release offset on a few models
    official = native_ + np.where(rng.random((N_MODELS, 2)) < 0.15, rng.normal(0, 0.01, (N_MODELS, 2)), 0.0)
    norms = np.array([m.mean_norm(vecs[i, "many_class"][0]) for i in range(N_MODELS)])
    rescored = np.array([not m.is_unit_length(n) for n in norms])
    print(f"      models: {N_MODELS}, unit length in practice: {int((~rescored).sum())}, re-scored: {int(rescored.sum())}")
    print(f"      reproduction within half a point: {m.reproduction_share(native_[rescored], official[rescored]):.2f}")
    for j, name in enumerate(TASKS):
        d = (unit_[rescored, j] - native_[rescored, j]) * 100
        print(f"      {name:12s} unit minus native, median {np.median(d):+.2f} pp, lower for {int((d < 0).sum())}/{len(d)}")

    print("\n[2/6] Ranking at the common footing")
    common_scores = official.copy()
    common_scores[rescored] = m.delta_corrected(official[rescored], unit_[rescored], native_[rescored])
    o, u = m.task_mean(official), m.task_mean(common_scores)
    pairs = m.discordant_pairs(o, u)
    own, passed = m.movers(o, u, rescored)
    tau = m.kendall_tau_b(o, u)
    print(f"      Kendall tau_b {tau:.3f}, swapped pairs {len(pairs)} of {N_MODELS * (N_MODELS - 1) // 2}, "
          f"own-score movers {own}, passed {passed}, largest move {int(np.abs(m.ranks(o) - m.ranks(u)).max())}")

    print("\n[3/6] Stability of swaps and per-task tests")
    rng = np.random.default_rng(m.BOOT_SEED)
    boot = {i: m.bootstrap_mean_change([per_draw[i, t][0] for t in TASKS], [per_draw[i, t][1] for t in TASKS], len(TASKS), rng=rng)
            for i in np.flatnonzero(rescored)}
    n_robust = m.robust_swaps(o, pairs, boot)
    print(f"      swaps stable under resampling of the draws: {n_robust} of {len(pairs)}")
    print(f"      effect class: {m.classify_effect(tau, own, n_robust)}")
    tests = m.wilcoxon_holm({t: (unit_[rescored, j] - native_[rescored, j]) for j, t in enumerate(TASKS)})
    for t, r in tests.items():
        print(f"      {t:12s} Holm p {r['p_holm']:.2g}, rank-biserial r {r['r']:+.2f}")

    print("\n[4/6] Scale sweep on the longest model (many-class task, relative to unit length)")
    i = int(np.argmax(np.where(rescored, lengths, -1)))
    sweep = m.scale_sweep(*vecs[i, "many_class"], TASKS["many_class"]["k"], scales=(0.1, 1.0, 10.0))
    print("      " + ", ".join(f"x{c:g}: {(s - sweep[1.0]) * 100:+.2f} pp" for c, s in sweep.items()))

    print("\n[5/6] Standardised probe")
    Xtr, y_tr, Xte, y_te = vecs[i, "many_class"]
    k = TASKS["many_class"]["k"]
    s1, _ = m.task_score(Xtr, y_tr, Xte, y_te, k, probe=m.fit_standardised_probe)
    s10, _ = m.task_score(Xtr, y_tr, Xte, y_te, k, transform=lambda Z: 10 * Z, probe=m.fit_standardised_probe)
    o1, _ = m.task_score(Xtr, y_tr, Xte, y_te, k)
    o10, _ = m.task_score(Xtr, y_tr, Xte, y_te, k, transform=lambda Z: 10 * Z)
    print(f"      official probe x1 {o1:.4f}, x10 {o10:.4f}; standardised probe x1 {s1:.4f}, x10 {s10:.4f}")

    print("\n[6/6] Implementation checks")
    ok = lambda b: "IDENTICAL" if b else "*** DIFFERS ***"
    # Eq. 2: probe on c*x with penalty C versus probe on x with penalty c^2 C (converged fits)
    X, y = Xtr[:200], y_tr[:200]
    c = 7.0
    a = m.fit_probe(c * X, y, C=1.0, max_iter=100000, tol=1e-12)
    b = m.fit_probe(X, y, C=m.rescale_penalty(c, 1.0), max_iter=100000, tol=1e-12)
    da, db = m.probe_scores(a, c * Xte), m.probe_scores(b, Xte)
    rel = np.abs(da - db).max() / np.abs(da).max()
    wrong = m.fit_probe(X, y, C=c, max_iter=100000, tol=1e-12)
    rel_wrong = np.abs(m.probe_scores(wrong, Xte) - da).max() / np.abs(da).max()
    agree = "AGREES" if rel < 1e-2 and np.array_equal(a.predict(c * Xte), b.predict(Xte)) else "*** DIFFERS ***"
    print(f"      rescaling identity, penalty c^2 C (relative tol 1e-2) .... {agree}"
          f"  [relative gap {rel:.1e}; with penalty c C instead: {rel_wrong:.1e}]")
    # standardised probe: predictions at x1 and x10
    p1 = m.fit_standardised_probe(X, y).predict(Xte)
    p10 = m.fit_standardised_probe(10 * X, y).predict(10 * Xte)
    print(f"      standardised probe, predictions x1 vs x10 ................ {ok(np.array_equal(p1, p10))}")
    # discordant pairs: vectorised versus a double loop
    loop = [(p, q) for p, q in itertools.combinations(range(N_MODELS), 2) if (o[p] - o[q]) * (u[p] - u[q]) < 0]
    print(f"      discordant pairs, vectorised vs loop ..................... {ok(loop == pairs)}")
    # Kendall tau_b: scipy versus the definition with tie corrections
    conc = sum(np.sign(o[p] - o[q]) * np.sign(u[p] - u[q]) for p, q in itertools.combinations(range(N_MODELS), 2))
    n0 = N_MODELS * (N_MODELS - 1) / 2
    t1 = sum(1 for p, q in itertools.combinations(range(N_MODELS), 2) if o[p] == o[q])
    t2 = sum(1 for p, q in itertools.combinations(range(N_MODELS), 2) if u[p] == u[q])
    tau_def = conc / np.sqrt((n0 - t1) * (n0 - t2))
    print(f"      Kendall tau_b, scipy vs definition (tol 1e-12) ........... {ok(abs(tau_def - tau) < 1e-12)}")
    # Holm: implementation versus a worked example (sorted 0.005, 0.01, 0.03, 0.04 times 4, 3, 2, 1,
    # made monotone: 0.02, 0.03, 0.06, 0.06), returned in input order
    print(f"      Holm adjustment vs worked example ........................ {ok(np.allclose(m.holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02]))}")
    # rank-biserial: implementation versus scipy ranks
    d = np.random.default_rng(2).normal(0.3, 1, 30).round(1)
    dd = d[d != 0]
    rr = rankdata(np.abs(dd))
    rb = (rr[dd > 0].sum() - rr[dd < 0].sum()) / rr.sum()
    print(f"      rank-biserial r, implementation vs scipy ranks ........... {ok(abs(rb - m.rank_biserial(d)) < 1e-12)}")
    # training draws: k per label, and the same draws on a second call
    draws = m.undersample_draws(y_tr, 8)
    per_label = all(np.all(np.bincount(y_tr[s], minlength=20) == 8) for s in draws)
    print(f"      training draws, 8 per label and repeatable ............... {'OK' if per_label and draws == m.undersample_draws(y_tr, 8) else '*** FAILS ***'}")


if __name__ == "__main__":
    main()
