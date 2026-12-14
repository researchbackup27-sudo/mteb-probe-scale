"""Normalisation status of the models at the top of the official seven-task classification ranking: how many are
unnormalised (and how many of those exceed 600 million parameters), normalised, closed (API) or unknown.
Reads norm_audit.csv and analysis/ranks_primary_7task_delta.csv; writes analysis/top_audit.json."""
import os
import csv, json
W = os.environ.get("MPS_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
audit = {r["model"]: r for r in csv.DictReader(open(f"{W}/norm_audit.csv"))}
ranks = sorted(((float(r["rank_official"]), r["model"]) for r in csv.DictReader(open(f"{W}/analysis/ranks_primary_7task_delta.csv"))))
def group(s):
    return {"normalized": "normalised", "normalized?": "normalised", "unnormalized": "unnormalised",
            "unnormalized?": "unnormalised", "api": "api", "unknown": "unknown"}.get(s, "unknown")
failed = {json.loads(l).get("model") for l in open(f"{W}/rescore_unnormalized_failures.jsonl")}
out = {}
for top in (20, 50, 78):
    ms = [m for r, m in ranks if r <= top]
    c = {"normalised": 0, "unnormalised": 0, "api": 0, "unknown": 0}
    big = fail = code = 0
    for m in ms:
        g = group(audit.get(m, {}).get("status", "unknown")); c[g] += 1
        if g == "unnormalised":
            p = audit[m].get("n_params")
            if p and float(p) > 6e8: big += 1
            elif m in failed: fail += 1
            else: code += 1  # at most 600M, loads only with code from the model repository
    out[f"top{top}"] = dict(n=len(ms), unnormalised_over_600M=big, unnormalised_failed_to_load=fail, unnormalised_repository_code=code, **c)
json.dump(out, open(f"{W}/analysis/top_audit.json", "w"), indent=1)
print(json.dumps(out, indent=1))
