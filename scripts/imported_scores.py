# Official scores imported from model cards (revision "external" in the results repository): how many, and does the ranking result hold without them?
import csv, json, math, os
from pathlib import Path
W = Path(os.environ.get("MPS_DATA", Path(__file__).resolve().parent.parent / "data"))
rank = {r["model"]: r for r in csv.DictReader(open(W / "analysis/ranks_primary_7task_delta.csv"))}
best = {}
for r in csv.DictReader(open(W / "official_scores.csv")):
    if r["model"] in rank and r["score"] and not r["task"].startswith("Imdb"):
        k = (r["model"], r["task"])
        if k not in best or float(r["score"]) > best[k][0]:
            best[k] = (float(r["score"]), r["revision"])
ext = {k for k, v in best.items() if v[1] == "external"}
models = {m for m, _ in ext}
def compare(names):
    o = [float(rank[m]["official_mean"]) for m in names]; u = [float(rank[m]["unit_mean"]) for m in names]
    c = d = to = tu = 0
    for i in range(len(names)):
        for j in range(i):
            a, b = o[i] - o[j], u[i] - u[j]
            to += a == 0; tu += b == 0
            c += a * b > 0; d += a * b < 0
    n = len(names) * (len(names) - 1) // 2
    place = lambda x, v: sum(y > v for y in x)
    return {"models": len(names), "pairs": n, "swaps": d, "swap_pct": 100 * d / n, "tau_b": (c - d) / math.sqrt((n - to) * (n - tu)),
            "max_move": max(abs(place(o, o[i]) - place(u, u[i])) for i, m in enumerate(names) if rank[m]["rescored"] == "True")}
out = {"cells": len(best), "imported_cells": len(ext), "imported_models": len(models), "all_seven_imported": sum(sum(k[0] == m for k in ext) == 7 for m in models),
       "rescored_with_imported": sorted(m for m in models if rank[m]["rescored"] == "True"),
       "all": compare(list(rank)), "without_imported": compare([m for m in rank if m not in models])}
json.dump(out, open(W / "analysis/imported_scores.json", "w"), indent=1); print(json.dumps(out, indent=1))
