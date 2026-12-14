"""Reproduction table (native re-score vs official score per task) and the table of re-scored models in the
upper half of the official seven-task classification ranking. Writes analysis/repro_table.json and
analysis/tophalf_table.json."""
import os
import json, statistics as st
import pandas as pd
W = os.environ.get("MPS_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
T7 = ["Banking77Classification", "MTOPDomainClassification", "MassiveIntentClassification", "MassiveScenarioClassification",
      "ToxicConversationsClassification", "TweetSentimentExtractionClassification", "AmazonCounterfactualClassification"]
EXCL3 = {"Omartificial-Intelligence-Space/Arabic-MiniLM-L12-v2-all-nli-triplet", "sdadas/mmlw-roberta-base", "sdadas/mmlw-roberta-large"}
off = pd.read_csv(f"{W}/official_scores.csv").groupby(["model", "task"]).score.max()
models = {m["model"]: m for m in json.load(open(f"{W}/analysis/results_tables.json"))["models"]}
nat = {}
for l in open(f"{W}/rescore_unnormalized.jsonl"):
    r = json.loads(l)
    if r["arm"] == "native" and r["model"] in models: nat[(r["model"], r["task"])] = r["main"]
repro = {}
for t in T7:
    d = [abs(nat[(m, t)] - off[(m, t)]) * 100 for m in models]
    dx = [abs(nat[(m, t)] - off[(m, t)]) * 100 for m in models if m not in EXCL3]
    repro[t] = {"cells": len(d), "within_0.5pp": sum(x <= 0.5 for x in d) / len(d), "within_0.01pp": sum(x <= 0.01 for x in d) / len(d),
                "median_abs_pp": st.median(d), "within_0.5pp_excl3": sum(x <= 0.5 for x in dx) / len(dx)}
d = [abs(nat[(m, t)] - off[(m, t)]) * 100 for m in models for t in T7]
dx = [abs(nat[(m, t)] - off[(m, t)]) * 100 for m in models for t in T7 if m not in EXCL3]
repro["all"] = {"cells": len(d), "within_0.5pp": sum(x <= 0.5 for x in d) / len(d), "within_0.01pp": sum(x <= 0.01 for x in d) / len(d),
                "within_0.5pp_excl3": sum(x <= 0.5 for x in dx) / len(dx)}
json.dump(repro, open(f"{W}/analysis/repro_table.json", "w"), indent=1)
ranks = pd.read_csv(f"{W}/analysis/ranks_primary_7task_delta.csv", index_col=0)
n = len(ranks)
top = []
for m, row in ranks.iterrows():
    if row.rescored and row.rank_official <= n / 2:
        top.append({"model": m, "official": int(row.rank_official), "unit": int(row.rank_unit), "norm": models[m]["native_norm"],
                    "change": (row.unit_mean - row.official_mean) * 100, "off_mean": row.official_mean * 100, "unit_mean": row.unit_mean * 100})
top.sort(key=lambda r: r["official"])
json.dump(top, open(f"{W}/analysis/tophalf_table.json", "w"), indent=1)
print(json.dumps(repro, indent=1)); print(json.dumps(top, indent=1))
