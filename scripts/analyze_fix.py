"""Sec. 6.4: does the standardised probe remove the scale dependence, and what does it cost?
Reads data/fixarms_pass1.jsonl (+ pass2 if present) and data/rescore_unnormalized.jsonl (native/unit arms).
Writes data/analysis_fix/fix_report.json. Excludes unit-in-practice models (|norm-1|<0.01) as in the main analysis."""
import json, collections, statistics as st, os
from scipy.stats import kendalltau
W = os.environ.get("MPS_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
TASKS7 = ["Banking77Classification","MTOPDomainClassification","MassiveIntentClassification","MassiveScenarioClassification",
          "ToxicConversationsClassification","TweetSentimentExtractionClassification","AmazonCounterfactualClassification"]
sc = collections.defaultdict(dict); norms = collections.defaultdict(list)
for l in open(f"{W}/rescore_unnormalized.jsonl"):
    r = json.loads(l)
    if r.get("task") not in TASKS7: continue
    sc[(r["model"], r["task"])][r["arm"]] = r["main"]
    if r.get("native_mean_norm") is not None: norms[r["model"]].append(r["native_mean_norm"])
unitlike = {m for m, v in norms.items() if abs(st.mean(v) - 1) < 0.01}
for f in ["fixarms_pass1.jsonl", "fixarms_pass2.jsonl"]:
    p = f"{W}/{f}"
    if os.path.exists(p):
        for l in open(p):
            r = json.loads(l)
            if r["task"] in TASKS7: sc[(r["model"], r["task"])][r["arm"]] = r["main"]
models = sorted({m for (m, t) in sc if m not in unitlike})
def complete(m, arms): return all(all(a in sc[(m, t)] for a in arms) for t in TASKS7)
rep = {}
for probe, a1, a10 in [("official", "native", "default_x10"), ("std", "std", "std_x10"), ("cvC", "cvC", "cvC_x10")]:
    ms = [m for m in models if complete(m, [a1, a10])]
    d = [(sc[(m, t)][a10] - sc[(m, t)][a1]) * 100 for m in ms for t in TASKS7]
    if not d: continue
    rep[f"invariance_{probe}"] = {"n_models": len(ms), "n_cells": len(d), "median_abs_pp": st.median(map(abs, d)),
                                  "max_abs_pp": max(map(abs, d)), "median_pp": st.median(d)}
# cost and ranking among complete models
ms = [m for m in models if complete(m, ["native", "unit", "std"])]
mean7 = {a: {m: st.mean(sc[(m, t)][a] for t in TASKS7) * 100 for m in ms} for a in ["native", "unit", "std"]}
cost_native = [mean7["std"][m] - mean7["native"][m] for m in ms]
cost_unit = [mean7["std"][m] - mean7["unit"][m] for m in ms]
rep["cost"] = {"n_models": len(ms), "std_minus_native_mean7_median_pp": st.median(cost_native),
               "std_minus_native_range": [min(cost_native), max(cost_native)],
               "std_minus_unit_mean7_median_pp": st.median(cost_unit),
               "n_std_below_native": sum(c < 0 for c in cost_native)}
pt = {}
for t in TASKS7:
    d = [(sc[(m, t)]["std"] - sc[(m, t)]["native"]) * 100 for m in ms]
    pt[t] = {"median_pp": st.median(d), "n_negative": sum(x < 0 for x in d), "n": len(d)}
rep["cost_per_task_std_minus_native"] = pt
def tau(a, b):
    x = [mean7[a][m] for m in ms]; y = [mean7[b][m] for m in ms]
    return kendalltau(x, y, variant="b").statistic
rep["kendall_within_rescored"] = {"native_vs_unit": tau("native", "unit"), "std_vs_unit": tau("std", "unit"),
                                  "std_vs_native": tau("std", "native")}
rep["n_unitlike_excluded"] = len(unitlike)
pt_cv = collections.defaultdict(list)
for (mm, t), v in sc.items():
    if "cvC" in v and "cvC_x10" in v and mm not in unitlike: pt_cv[t].append(abs(v["cvC_x10"] - v["cvC"]) * 100)
if pt_cv:
    rep["invariance_cvC_per_task"] = {t: {"max_abs_pp": max(v), "median_abs_pp": st.median(v), "n": len(v)} for t, v in pt_cv.items()}
os.makedirs(f"{W}/analysis_fix", exist_ok=True)
json.dump(rep, open(f"{W}/analysis_fix/fix_report.json", "w"), indent=1)
print(json.dumps(rep, indent=1))
