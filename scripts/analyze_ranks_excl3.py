"""Rank change under a common footing, without the three models that do not reproduce their official scores.
Population: the 254 models with all 8 official MTEB(eng, v2) classification scores.
Unit-footing score = re-scored 'unit' arm for re-scored models, official score otherwise
(normalized models: unit == native by construction)."""
import os
import json, sys, numpy as np, pandas as pd
from scipy.stats import kendalltau, wilcoxon
W = os.environ.get("MPS_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
OUT = f"{W}/analysis_excl3"
os.makedirs(OUT, exist_ok=True)
off = pd.read_csv(f"{W}/official_scores.csv").pivot_table(index="model", columns="task", values="score")
off = off.dropna()
T8 = list(off.columns); T7 = [t for t in T8 if t != "ImdbClassification"]
rs = [json.loads(l) for f in sys.argv[1:] for l in open(f)]
rs = pd.DataFrame(rs)
EXCL3 = {"Omartificial-Intelligence-Space/Arabic-MiniLM-L12-v2-all-nli-triplet", "sdadas/mmlw-roberta-base", "sdadas/mmlw-roberta-large"}
rs = rs[~rs.model.isin(EXCL3)]  # the three models whose native scores do not reproduce the official ones
rs = rs[rs.arm.isin(["native", "unit"])].drop_duplicates(["model", "arm", "task"], keep="last")
nat = rs[rs.arm == "native"].pivot(index="model", columns="task", values="main")
uni = rs[rs.arm == "unit"].pivot(index="model", columns="task", values="main")
pe = {(r.model, r.arm, r.task): np.array(r.per_exp, dtype=float) for r in rs.itertuples() if isinstance(r.per_exp, list) and len(r.per_exp)}
done = [m for m in uni.index if m in off.index and all(t in uni.columns and pd.notna(uni.loc[m, t]) for t in T7)]
# measured-length check of the audit: a model whose native vectors already have unit length (|mean norm - 1| < 0.01)
# is normalized in practice; it keeps its official score and is not counted as re-scored
_norm = rs[rs.arm == "native"].groupby("model").native_mean_norm.mean()
unit_in_practice = sorted(m for m in done if abs(_norm.get(m, 0) - 1) < 0.01)
done = [m for m in done if m not in unit_in_practice]
rep = {"n_population": int(len(off)), "n_rescored_complete_7task": len(done), "unit_in_practice": unit_in_practice}
# reproduction check: native vs official, per cell
cells = [(m, t, nat.loc[m, t], off.loc[m, t]) for m in done for t in T7 if t in nat.columns and pd.notna(nat.loc[m, t])]
d = np.array([abs(a - b) for _, _, a, b in cells])
rep["repro_cells"] = int(len(d)); rep["repro_within_0.5pt"] = float((d <= 0.005).mean()) if len(d) else None
rep["repro_exact_1e-6"] = float((d <= 1e-6).mean()) if len(d) else None
bad = sorted({m for m, t, a, b in cells if abs(a - b) > 0.005})
rep["models_flagged_repro"] = bad
def ranks(score):  # 1 = best
    return score.rank(ascending=False, method="min")
res = {}
for label, tasks, how in [("primary_7task_delta", T7, "delta"), ("secondary_8task_imdb_official_delta", T8, "delta"),
                         ("planv1_7task_direct", T7, "direct"), ("planv1_8task_imdb_official_direct", T8, "direct")]:
    o = off[tasks].mean(axis=1)
    u = off[tasks].copy()
    for m in done:
        for t in tasks:
            if t == "ImdbClassification": continue
            # delta: official + (unit - native), both re-scored under the same current protocol
            u.loc[m, t] = off.loc[m, t] + (uni.loc[m, t] - nat.loc[m, t]) if how == "delta" else uni.loc[m, t]
    u = u.mean(axis=1)
    ro, ru = ranks(o), ranks(u)
    dr = (ro - ru)  # positive = moved up under unit footing
    tau = kendalltau(o, u, variant="b").statistic
    moved = dr[dr != 0]
    res[label] = {"kendall_tau_b": float(tau), "n_rank_changed": int((dr != 0).sum()),
                  "n_abs_ge5": int((dr.abs() >= 5).sum()), "n_abs_ge10": int((dr.abs() >= 10).sum()),
                  "max_abs_displacement": int(dr.abs().max()),
                  "rescored_moved": int(sum(1 for m in done if dr[m] != 0)),
                  "non_rescored_moved": int(sum(1 for m in dr.index if m not in done and dr[m] != 0))}
    # pair-level view: discordant pairs, own-score movers, robust swaps
    idx = list(o.index); ov = o.values; uv = u.values; N = len(idx)
    do_ = np.sign(ov[:, None] - ov[None, :]); du_ = np.sign(uv[:, None] - uv[None, :])
    iu = np.triu_indices(N, 1)
    disc = (do_[iu] * du_[iu]) < 0
    pairs = [(idx[i], idx[j]) for i, j, dsc in zip(iu[0], iu[1], disc) if dsc]
    rset = set(done)
    own_delta = {m: float(u[m] - o[m]) for m in done}
    rng = np.random.default_rng(0); B = 2000
    ttasks = [t for t in tasks if t != "ImdbClassification"]
    boot = {}
    for m in done:  # bootstrap of this model's mean delta over tasks: resample its 10 experiments within each task
        acc = np.zeros(B)
        for t in ttasks:
            a, b_ = pe.get((m, "unit", t)), pe.get((m, "native", t))
            if a is None or b_ is None or len(a) != len(b_):
                acc += (uni.loc[m, t] - nat.loc[m, t]); continue
            dd = a - b_; k = rng.integers(0, len(dd), size=(B, len(dd)))
            acc += dd[k].mean(axis=1)
        boot[m] = acc / len(tasks)
    robust = 0
    for a_, b_ in pairs:
        gap = o[a_] - o[b_]
        dist = gap + boot.get(a_, np.zeros(B)) - boot.get(b_, np.zeros(B))
        lo, hi = np.percentile(dist, [2.5, 97.5])
        if (gap > 0 and hi < 0) or (gap < 0 and lo > 0): robust += 1
    res[label].update({
        "n_pairs_total": int(N * (N - 1) // 2), "n_pairs_swapped": int(disc.sum()),
        "n_pairs_swapped_both_rescored": int(sum(1 for a_, b_ in pairs if a_ in rset and b_ in rset)),
        "n_pairs_swapped_robust": int(robust),
        "n_models_own_score_changed_ge_0.5pt": int(sum(1 for m in done if abs(own_delta[m]) >= 0.005)),
        "n_models_moved_by_own_rescore": int(sum(1 for m in done if dr[m] != 0 and own_delta[m] != 0)),
        "n_models_moved_only_by_being_passed": int(sum(1 for m in dr.index if m not in rset and dr[m] != 0)),
        "rescored_models": sorted(done)})
    tab = pd.DataFrame({"official_mean": o, "unit_mean": u, "rank_official": ro, "rank_unit": ru, "delta_rank": dr,
                        "rescored": [m in done for m in o.index]}).sort_values("rank_official")
    tab.to_csv(f"{OUT}/ranks_{label}.csv")
# H1: per-model unit - native (7-task mean), Wilcoxon per task with Holm
diffs = {t: [uni.loc[m, t] - nat.loc[m, t] for m in done] for t in T7}
pv = {t: (wilcoxon(v).pvalue if len(v) >= 6 and np.any(np.array(v) != 0) else np.nan) for t, v in diffs.items()}
order = sorted([t for t in pv if pd.notna(pv[t])], key=lambda t: pv[t]); k = len(order); holm = {}
running = 0
for i, t in enumerate(order):
    running = max(running, min(1, pv[t] * (k - i))); holm[t] = running
res["H1_per_task"] = {t: {"median_diff_pts": float(np.median(diffs[t]) * 100), "mean_diff_pts": float(np.mean(diffs[t]) * 100),
                          "p_wilcoxon": (float(pv[t]) if pd.notna(pv[t]) else None), "p_holm": holm.get(t)} for t in T7}
m7 = [np.mean([uni.loc[m, t] - nat.loc[m, t] for t in T7]) * 100 for m in done]
res["H1_model_7task_mean_diff_pts"] = {"median": float(np.median(m7)) if m7 else None, "min": float(np.min(m7)) if m7 else None,
                                        "max": float(np.max(m7)) if m7 else None}
rep.update(res)
json.dump(rep, open(f"{OUT}/rank_report.json", "w"), indent=1)
print(json.dumps(rep, indent=1))
