"""Scale-sweep summary (score table, last two columns; Sec. 6.2), restricted to the re-scored models
(results_tables.json 'models') that have all seven tasks in scale_sweep_all.jsonl. Change relative to scale 1.0
(unit length), in percentage points. Writes analysis/scale_sweep_summary_rescored.json."""
import os
import json, collections, statistics as st
W = os.environ.get("MPS_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
T7 = ["Banking77Classification", "MTOPDomainClassification", "MassiveIntentClassification", "MassiveScenarioClassification",
      "ToxicConversationsClassification", "TweetSentimentExtractionClassification", "AmazonCounterfactualClassification"]
res = {m["model"] for m in json.load(open(f"{W}/analysis/results_tables.json"))["models"]}
s = collections.defaultdict(dict)
for l in open(f"{W}/scale_sweep_all.jsonl"):
    r = json.loads(l); m = r["model_dir"].replace("__", "/", 1)
    if m in res and r["task"] in T7: s[(m, r["task"])][r["scale"]] = r["main"] * 100
models = sorted(m for m in res if all((m, t) in s and len(s[(m, t)]) == 7 for t in T7))
out = {"n_models": len(models), "models": models}
for name, tasks in [(t, [t]) for t in T7] + [("mean7", T7)]:
    d = {}
    for sc in [0.03, 0.1, 10.0, 30.0]:
        ch = [st.mean(s[(m, t)][sc] - s[(m, t)][1.0] for t in tasks) for m in models]
        d[f"median_x{sc}"] = st.median(ch)
        if sc == 10.0: d["n_better_at_x10"] = sum(c > 0 for c in ch)
    out[name] = d
json.dump(out, open(f"{W}/analysis/scale_sweep_summary_rescored.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "models"}, indent=0))
