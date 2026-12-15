"""Alternative common lengths (x0.1 and x10 of unit length) on the subset of models that were encoded: the re-scored
unnormalised models and the normalised models embedded for this check. For each footing c, a model's task score is
its official score plus (score of its unit-length vectors times c minus its native score), the delta correction of the
paper; the seven-task means are ranked within the subset and compared with the official order. Reads
official_scores.csv, rescore_unnormalized.jsonl, rescore_normalized.jsonl, scale_sweep_all.jsonl and
scale_sweep_alt.jsonl; writes analysis_alt/alt_report.json."""
import os, json, collections
import numpy as np, pandas as pd
from scipy.stats import kendalltau
W = os.environ.get("MPS_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
T7 = ["Banking77Classification", "MTOPDomainClassification", "MassiveIntentClassification", "MassiveScenarioClassification",
      "ToxicConversationsClassification", "TweetSentimentExtractionClassification", "AmazonCounterfactualClassification"]
SC = (0.1, 1.0, 10.0)
off = pd.read_csv(f"{W}/official_scores.csv").groupby(["model", "task"]).score.max()
pop = set(pd.read_csv(f"{W}/official_scores.csv").pivot_table(index="model", columns="task", values="score").dropna().index)
rescored = [m["model"] for m in json.load(open(f"{W}/analysis/results_tables.json"))["models"]]
nat = {}
for f in ("rescore_unnormalized.jsonl", "rescore_normalized.jsonl"):
    p = f"{W}/{f}"
    if os.path.exists(p):
        for l in open(p):
            r = json.loads(l)
            if r["arm"] == "native": nat[(r["model"], r["task"])] = r["main"]
normalized = sorted({json.loads(l)["model"] for l in open(f"{W}/rescore_normalized.jsonl")}) if os.path.exists(f"{W}/rescore_normalized.jsonl") else []
sw = collections.defaultdict(dict)
for f in ("scale_sweep_all.jsonl", "scale_sweep_alt.jsonl"):
    p = f"{W}/{f}"
    if os.path.exists(p):
        for l in open(p):
            r = json.loads(l)
            sw[(r["model_dir"], r["task"])][r["scale"]] = r["main"]
def complete(m):
    d = m.replace("/", "__")
    return m in pop and all((m, t) in nat and (m, t) in off and all(c in sw.get((d, t), {}) for c in SC) for t in T7)
subset = [m for m in rescored + normalized if complete(m)]
n_res = sum(m in rescored for m in subset)
o = np.array([np.mean([off[(m, t)] for t in T7]) for m in subset])
def ranks(x): return np.array([1 + int((x > v).sum()) for v in x])
rep = {"n_subset": len(subset), "n_rescored": n_res, "n_normalized": len(subset) - n_res, "footings": {}}
dr = {}
for c in SC:
    u = np.array([np.mean([off[(m, t)] + sw[(m.replace("/", "__"), t)][c] - nat[(m, t)] for t in T7]) for m in subset])
    i, j = np.triu_indices(len(subset), 1)
    disc = int((np.sign(o[i] - o[j]) * np.sign(u[i] - u[j]) < 0).sum())
    d = ranks(o) - ranks(u)  # positive = moves up
    dr[c] = d
    res_idx = [k for k, m in enumerate(subset) if m in rescored]
    rep["footings"][str(c)] = {"kendall_tau_b": float(kendalltau(o, u, variant="b").statistic), "n_pairs": int(len(i)),
                                "n_pairs_swapped": disc, "rescored_down": int((d[res_idx] < 0).sum()),
                                "rescored_up": int((d[res_idx] > 0).sum()), "max_abs_move": int(np.abs(d).max()),
                                "median_mean7_change_rescored": float(np.median((u - o)[res_idx])),
                                "normalized_loss_q75": float(np.percentile(-np.delete(u - o, res_idx), 75)) if len(subset) > len(res_idx) else None,
                                "normalized_loss_max": float(np.max(-np.delete(u - o, res_idx))) if len(subset) > len(res_idx) else None,
                                "median_mean7_change_normalized": float(np.median(np.delete(u - o, res_idx))) if len(subset) > len(res_idx) else None}
res_idx = [k for k, m in enumerate(subset) if m in rescored]
for c in (0.1, 10.0):
    a, b = np.sign(dr[1.0][res_idx]), np.sign(dr[c][res_idx])
    rep["footings"][str(c)]["rescored_same_direction_as_unit"] = int((a == b).sum())
norm_sub = [m for m in subset if m not in rescored]
cells = [(m, t) for m in norm_sub for t in T7]
within = [abs(nat[c] - off[c]) <= 0.005 for c in cells]
rep["normalized_repro_within_0.5pt"] = float(np.mean(within)) if cells else None
rep["normalized_repro_by_task"] = {t: float(np.mean([abs(nat[(m, t)] - off[(m, t)]) <= 0.005 for m in norm_sub])) for t in T7} if norm_sub else {}
rep["normalized_models_off_any_task"] = int(sum(any(abs(nat[(m, t)] - off[(m, t)]) > 0.005 for t in T7) for m in norm_sub))
if norm_sub:
    sh = {(m, t): sw[(m.replace("/", "__"), t)][1.0] - nat[(m, t)] for m in norm_sub for t in T7}
    rep["normalized_unit_max_task_shift"] = float(max(abs(v) for v in sh.values()))
    rep["normalized_unit_max_mean7_shift"] = float(max(abs(np.mean([sh[(m, t)] for t in T7])) for m in norm_sub))
    u1 = np.array([np.mean([off[(m, t)] + sw[(m.replace("/", "__"), t)][1.0] - nat[(m, t)] for t in T7]) for m in subset])
    ni = [k for k, m in enumerate(subset) if m not in rescored]
    rep["unit_pairs_swapped_both_normalized"] = int(sum(np.sign(o[a] - o[b]) * np.sign(u1[a] - u1[b]) < 0 for x, a in enumerate(ni) for b in ni[x + 1:]))
os.makedirs(f"{W}/analysis_alt", exist_ok=True)
json.dump(rep, open(f"{W}/analysis_alt/alt_report.json", "w"), indent=1)
print(json.dumps(rep, indent=1))
