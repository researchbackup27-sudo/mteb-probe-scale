"""Models above 600 million parameters re-scored on GPU in half precision (rescore_large.jsonl). For each model and task:
which length convention the official score matches (raw or unit-length vectors, within 0.5 points), and the model's rank
among the 254 models if all seven of its scores were computed with raw vectors or all with unit-length vectors, the other
253 models keeping their official seven-task mean. Also: the same convention check for the 37 re-scored models up to 600M
parameters, and the ranking with the three already-unit-length scores of bekko-static-embedding-v1 left unchanged.
Reads official_scores.csv, rescore_large.jsonl, rescore_unnormalized.jsonl, analysis/results_tables.json. Writes analysis/large_models.json."""
import csv, json, math, os
from pathlib import Path
W = Path(os.environ.get("MPS_DATA", Path(__file__).resolve().parent.parent / "data"))
T = ["Banking77", "MTOPDomain", "MassiveIntent", "MassiveScenario", "ToxicConversations", "TweetSentimentExtraction", "AmazonCounterfactual"]
off, rev = {}, {}
for r in csv.DictReader(open(W / "official_scores.csv")):
    if r["score"]:
        k = (r["model"], r["task"].replace("Classification", "")); s = float(r["score"])
        if k not in off or s > off[k]: off[k], rev[k] = s, r["revision"]
pop = [m for m in {k[0] for k in off} if all((m, t) in off for t in T + ["Imdb"])]
mean = {m: sum(off[m, t] for t in T) / 7 for m in pop}
def load(f):
    d, info = {}, {}
    for l in open(W / f):
        r = json.loads(l); d[r["model"], r["arm"], r["task"].replace("Classification", "")] = r["main"]; info.setdefault(r["model"], r)
    return d, info
def rank(m, v): return 1 + sum(mean[x] > v for x in pop if x != m)
big, info = load("rescore_large.jsonl"); out = {"n_population": len(pop), "models": []}
for m in sorted(info, key=lambda m: -mean[m]):
    cells, arm = {}, lambda a: [big[m, a, t] for t in T]
    for t in T:
        n, u, o = (100 * x for x in (big[m, "native", t], big[m, "unit", t], off[m, t]))
        cells[t] = {"official": o, "raw": n, "unit": u, "raw_diff": n - o, "unit_diff": u - o, "imported": rev[m, t] == "external", "raw_ok": abs(n - o) <= .5, "unit_ok": abs(u - o) <= .5}
    avg = {a: 100 * sum(arm(a)) / 7 for a in ("native", "unit", "x0.1", "x10", "std", "std_x10")}
    out["models"].append({"model": m, "dtype": info[m]["dtype"], "norm": info[m]["norm_mean"], "official_mean": 100 * mean[m], "rank_official": rank(m, mean[m]),
        "rank_raw": rank(m, avg["native"] / 100), "rank_unit": rank(m, avg["unit"] / 100), "mean": avg, "n_raw_ok": sum(c["raw_ok"] for c in cells.values()), "n_unit_ok": sum(c["unit_ok"] for c in cells.values()),
        "n_either_ok": sum(c["raw_ok"] or c["unit_ok"] for c in cells.values()), "n_closer_unit_exact": sum(abs(c["unit_diff"]) <= .05 and abs(c["raw_diff"]) > .05 for c in cells.values()), "n_closer_raw_exact": sum(abs(c["raw_diff"]) <= .05 and abs(c["unit_diff"]) > .05 for c in cells.values()),
        "std_x10_max_change": max(abs(100 * (big[m, "std_x10", t] - big[m, "std", t])) for t in T), "raw_x10_max_change": max(abs(100 * (big[m, "x10", t] - big[m, "native", t])) for t in T), "cells": cells})
sm, _ = load("rescore_unnormalized.jsonl"); M = [x["model"] for x in json.load(open(W / "analysis/results_tables.json"))["models"]]
hit = [(m, t) for m in M for t in T if abs(sm[m, "unit", t] - off[m, t]) < 1e-5 and abs(sm[m, "native", t] - off[m, t]) > 1e-3]
new = dict(mean)
for m in M: new[m] = mean[m] + sum(0 if (m, t) in hit else sm[m, "unit", t] - sm[m, "native", t] for t in T) / 7
P = sorted(pop); c = d = a0 = b0 = 0
for i in range(len(P)):
    for j in range(i):
        x, y = mean[P[i]] - mean[P[j]], new[P[i]] - new[P[j]]; a0 += x == 0; b0 += y == 0; c += x * y > 0; d += x * y < 0
n = len(P) * (len(P) - 1) // 2; rk = lambda s, m: 1 + sum(v > s[m] for v in s.values())
out["already_unit_in_37"] = {"cells": hit, "swaps": d, "tau_b": (c - d) / math.sqrt((n - a0) * (n - b0)), "max_move": max(abs(rk(mean, m) - rk(new, m)) for m in M),
    "fall": sum(rk(new, m) > rk(mean, m) for m in M), "rise": sum(rk(new, m) < rk(mean, m) for m in M), "ranks": {m: [rk(mean, m), rk(new, m)] for m in {h[0] for h in hit}}}
json.dump(out, open(W / "analysis/large_models.json", "w"), indent=1)
for x in out["models"]: print(f"{x['model'].split('/')[1][:26]:26} {x['dtype']} norm {x['norm']:.1f} off#{x['rank_official']} raw#{x['rank_raw']} unit#{x['rank_unit']} | mean off {x['official_mean']:.2f} raw {x['mean']['native']:.2f} unit {x['mean']['unit']:.2f} std {x['mean']['std']:.2f} | ok raw {x['n_raw_ok']} unit {x['n_unit_ok']} either {x['n_either_ok']} exact u/r {x['n_closer_unit_exact']}/{x['n_closer_raw_exact']} | x10 {x['raw_x10_max_change']:.2f} std {x['std_x10_max_change']:.3f}")
print(out["already_unit_in_37"])
