"""Second implementation of the ranking statistics. Uses only:
  - data/indep_all.jsonl (scores from indep_probe.py, which does not call the benchmark's evaluation code),
  - data/official_scores.csv (official leaderboard values),
  - the mean vector length of each model, read from the embedding cache or, without it, from data/indep_mean_norms.csv.
Own implementations of the ranking, Kendall's tau-b and the discordant-pair count (no scipy).
Unit-footing score per (model, task) = official + (unit - native), 7 non-IMDb tasks, population = models with all
8 official scores. Prints tau-b, discordant pairs D, and the number of re-scored models whose own score changed."""
import os
import csv
import json
import sys
from collections import defaultdict

W = os.environ.get("MPS_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
T7 = ["Banking77Classification", "MTOPDomainClassification", "MassiveIntentClassification",
      "MassiveScenarioClassification", "ToxicConversationsClassification",
      "TweetSentimentExtractionClassification", "AmazonCounterfactualClassification"]

official = defaultdict(dict)
for row in csv.DictReader(open(f"{W}/official_scores.csv")):
    if row["score"]:
        official[row["model"]][row["task"]] = float(row["score"])
population = [m for m, d in official.items() if len(d) == 8]

scores = defaultdict(dict)
for line in open(sys.argv[1] if len(sys.argv) > 1 else f"{W}/indep_all.jsonl"):
    r = json.loads(line)
    if "arm" in r:
        scores[r["model_dir"]][(r["arm"], r["task"])] = r["main"]

def model_dir(name):
    return name.replace("/", "__")

rescored = [m for m in population
            if all((a, t) in scores.get(model_dir(m), {}) for a in ("native", "unit") for t in T7)]
import numpy as np  # noqa: E402
def mean_norm(m):  # mean length of the cached Banking77 vectors; data/indep_mean_norms.csv holds the same values
    import json as _j, csv as _c
    d = f"{W}/emb_cache/{model_dir(m)}/Banking77Classification"
    if os.path.exists(f"{d}/dimension"):
        dim = int(open(f"{d}/dimension").read().strip()); v = np.fromfile(f"{d}/vectors.npy", dtype=np.float32)
        v = v[: (len(v) // dim) * dim].reshape(-1, dim)
        rows = sorted(set(_j.load(open(f"{d}/index.json")).values()))  # only rows the index points to (file is preallocated)
        return float(np.linalg.norm(v[rows], axis=1).mean())
    return {r["model_dir"]: float(r["mean_norm_banking77"]) for r in _c.DictReader(open(f"{W}/indep_mean_norms.csv"))}[model_dir(m)]
unit_in_practice = [m for m in rescored if abs(mean_norm(m) - 1) < 0.01]
rescored = [m for m in rescored if m not in unit_in_practice]
off_mean, new_mean = {}, {}
for m in population:
    o = [official[m][t] for t in T7]
    n = list(o)
    if m in rescored:
        s = scores[model_dir(m)]
        n = [official[m][t] + (s[("unit", t)] - s[("native", t)]) for t in T7]
    off_mean[m] = sum(o) / len(o)
    new_mean[m] = sum(n) / len(n)

def sign(x):
    return (x > 0) - (x < 0)

conc = disc = ties_x = ties_y = 0
for i in range(len(population)):
    for j in range(i + 1, len(population)):
        a, b = population[i], population[j]
        sx = sign(off_mean[a] - off_mean[b])
        sy = sign(new_mean[a] - new_mean[b])
        if sx == 0 and sy == 0:
            continue
        if sx == 0:
            ties_x += 1
        elif sy == 0:
            ties_y += 1
        elif sx == sy:
            conc += 1
        else:
            disc += 1
tau_b = (conc - disc) / (((conc + disc + ties_x) * (conc + disc + ties_y)) ** 0.5)
own_changed = sum(1 for m in rescored if abs(new_mean[m] - off_mean[m]) > 0)
result = {"n_population": len(population), "n_rescored": len(rescored), "unit_in_practice": unit_in_practice, "kendall_tau_b": tau_b,
          "discordant_pairs": disc, "concordant_pairs": conc, "rescored_with_changed_score": own_changed}
print(json.dumps(result, indent=1))
json.dump(result, open(f"{W}/analysis/indep_rank_report.json", "w"), indent=1)
