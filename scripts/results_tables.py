"""Numbers for the Results tables, read only from saved outputs. Writes data/analysis/results_tables.json.
Per task (re-scored models, unit minus native): n, median, mean with bootstrap 95% CI (10,000 resamples of models,
seed 0), Wilcoxon signed-rank p, Holm-adjusted p, matched-pairs rank-biserial r. Ranking summaries are copied from
the rank reports (main, IMDb-official, direct substitution, 3-model exclusion, independent script)."""
import os
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

W = os.environ.get("MPS_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
T7 = ["Banking77Classification", "MTOPDomainClassification", "MassiveIntentClassification",
      "MassiveScenarioClassification", "ToxicConversationsClassification",
      "TweetSentimentExtractionClassification", "AmazonCounterfactualClassification"]
rs = pd.DataFrame([json.loads(l) for l in open(f"{W}/rescore_unnormalized.jsonl")])
rs = rs[rs.arm.isin(["native", "unit"])].drop_duplicates(["model", "arm", "task"], keep="last")
nat = rs[rs.arm == "native"].pivot(index="model", columns="task", values="main")
uni = rs[rs.arm == "unit"].pivot(index="model", columns="task", values="main")
norm = rs[rs.arm == "native"].groupby("model").native_mean_norm.mean()
done = [m for m in uni.index if all(pd.notna(uni.loc[m, t]) and pd.notna(nat.loc[m, t]) for t in T7)]
_unit = set(json.load(open(f"{W}/analysis/rank_report.json"))["unit_in_practice"])
done = [m for m in done if m not in _unit]
rng = np.random.default_rng(0)


def rank_biserial(d):
    d = d[d != 0]
    r = rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum()) if len(d) else 0.0


per_task, pvals = {}, {}
for t in T7 + ["mean7"]:
    d = (np.array([np.mean([uni.loc[m, x] - nat.loc[m, x] for x in T7]) for m in done]) if t == "mean7"
         else np.array([uni.loc[m, t] - nat.loc[m, t] for m in done])) * 100
    boot = rng.choice(d, size=(10000, len(d)), replace=True).mean(axis=1)
    p = float(wilcoxon(d).pvalue)
    per_task[t] = {"n": len(d), "median_pp": float(np.median(d)), "mean_pp": float(d.mean()),
                   "mean_ci95_pp": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                   "min_pp": float(d.min()), "max_pp": float(d.max()), "n_negative": int((d < 0).sum()),
                   "p_wilcoxon": p, "rank_biserial": rank_biserial(d)}
    if t != "mean7":
        pvals[t] = p
order = sorted(pvals, key=pvals.get)
running = 0.0
for i, t in enumerate(order):
    running = max(running, min(1.0, pvals[t] * (len(order) - i)))
    per_task[t]["p_holm"] = running

reports = {k: json.load(open(f"{W}/{p}")) for k, p in
           [("main", "analysis/rank_report.json"), ("excl3", "analysis_excl3/rank_report.json")]}
rank_rows = {
    "primary_7task_delta": reports["main"]["primary_7task_delta"],
    "imdb_official_8task_delta": reports["main"]["secondary_8task_imdb_official_delta"],
    "direct_7task": reports["main"]["planv1_7task_direct"],
    "excl3_7task_delta": reports["excl3"]["primary_7task_delta"],
}
keep = ["kendall_tau_b", "n_pairs_total", "n_pairs_swapped", "n_pairs_swapped_robust", "n_pairs_swapped_both_rescored",
        "n_models_moved_by_own_rescore", "n_models_moved_only_by_being_passed", "max_abs_displacement"]
rank_rows = {k: {kk: v[kk] for kk in keep} | {"n_rescored": len(v["rescored_models"])} for k, v in rank_rows.items()}
try:
    rank_rows["independent_script"] = json.load(open(f"{W}/analysis/indep_rank_report.json"))
except FileNotFoundError:
    pass
tab = pd.read_csv(f"{W}/analysis/ranks_primary_7task_delta.csv", index_col=0)
r = tab[tab.rescored]
models = []
for m in done:
    models.append({"model": m, "native_norm": float(norm[m]),
                   "mean7_change_pp": float(np.mean([uni.loc[m, t] - nat.loc[m, t] for t in T7]) * 100),
                   "rank_official": int(r.loc[m, "rank_official"]), "rank_unit": int(r.loc[m, "rank_unit"])})
out = {"per_task": per_task, "rankings": rank_rows, "models": models,
       "n_down": int((r.delta_rank < 0).sum()), "n_up": int((r.delta_rank > 0).sum()),
       "n_rescored_top_half": int((r.rank_official <= len(tab) // 2).sum()),
       "norm_range": [float(norm[done].min()), float(norm[done].max())],
       "spearman_norm_vs_change": float(pd.Series([x["native_norm"] for x in models]).rank().corr(
           pd.Series([x["mean7_change_pp"] for x in models]).rank()))}
json.dump(out, open(f"{W}/analysis/results_tables.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in ["n_down", "n_up", "n_rescored_top_half", "norm_range", "spearman_norm_vs_change"]}))
for t, v in per_task.items():
    print(f"{t[:22]:22s} med {v['median_pp']:+.2f} mean {v['mean_pp']:+.2f} CI [{v['mean_ci95_pp'][0]:+.2f},{v['mean_ci95_pp'][1]:+.2f}] "
          f"neg {v['n_negative']}/{v['n']} p_holm {v.get('p_holm', float('nan')):.1e} r {v['rank_biserial']:+.2f}")
