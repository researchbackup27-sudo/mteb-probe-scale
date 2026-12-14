# Which mteb release produced the official AmazonCounterfactual and ToxicConversations scores of the re-scored models?
# Reads the result JSON files of the local results clone at the revision recorded in official_scores.csv.
# Writes analysis/release_versions.json.
import json, os, csv, statistics as st, collections
W = os.environ.get("MPS_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
C = os.environ.get("MTEB_RESULTS", os.path.join(W, "mteb_cache", "remote", "results"))
norms = collections.defaultdict(list); models = set()
for l in open(f"{W}/rescore_unnormalized.jsonl"):
    r = json.loads(l); models.add(r["model"])
    if r.get("native_mean_norm") is not None: norms[r["model"]].append(r["native_mean_norm"])
models = {m for m in models if m in norms and abs(st.mean(norms[m]) - 1) >= 0.01}
rev = {}
for r in csv.DictReader(open(f"{W}/official_scores.csv")):
    rev.setdefault((r["model"], r["task"]), []).append(r["revision"])
out = collections.defaultdict(dict)
for t in ["AmazonCounterfactualClassification", "ToxicConversationsClassification"]:
    for m in sorted(models):
        vs = []
        for rv in rev.get((m, t), []):
            p = f"{C}/{m.replace('/', '__')}/{rv}/{t}.json"
            if os.path.exists(p):
                vs.append({"revision_dir": rv, "mteb_version": json.load(open(p)).get("mteb_version")})
        out[t][m] = vs
summ = {}
for t, d in out.items():
    first = [ (v[0]["mteb_version"] if v else "missing") for v in d.values()]
    summ[t] = {"n_models": len(d), "version_of_first_listed_file": dict(collections.Counter(map(str, first))),
               "n_external_dir": sum(any(x["revision_dir"] == "external" for x in v) for v in d.values()),
               "n_multiple_files": sum(len(v) > 1 for v in d.values())}
json.dump({"summary": summ, "per_model": out}, open(f"{W}/analysis/release_versions.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
