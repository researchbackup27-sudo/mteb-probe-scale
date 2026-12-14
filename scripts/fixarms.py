"""Fix arms: same cached embeddings, mteb's own evaluate(), but a scale-robust probe.
  std      : StandardScaler -> LogisticRegression(max_iter=100)            (exactly invariant to global/per-dim scale)
  cvC      : LogisticRegressionCV(Cs=logspace(-4,6,21), 4-fold stratified)  (C tuned on the few-shot train set)
  std_x10, cvC_x10 : the same after multiplying embeddings by 10 (direct invariance check)
  default, default_x10 : the official probe, for reference on the same run
Usage: fixarms.py OUT_JSONL MODEL[,MODEL...] [--tasks T1,T2]"""
import os
import argparse, json, time, warnings, numpy as np, mteb
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
from mteb.cache import ResultCache
from mteb.models.cache_wrappers import CachedEmbeddingWrapper
warnings.filterwarnings("ignore")
W = os.environ.get("MPS_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
ns = {}; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rescore.py")).read().split("ap = argparse.ArgumentParser()")[0], ns)
Transformed = ns["Transformed"]
PROBES = {
    "default": lambda: LogisticRegression(max_iter=100),
    "std": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=100)),
    "cvC": lambda: LogisticRegressionCV(Cs=np.logspace(-4, 6, 21), cv=StratifiedKFold(4, shuffle=True, random_state=0),
                                        max_iter=1000, scoring="accuracy", n_jobs=-1),
}
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("models"); ap.add_argument("--tasks", default=None); ap.add_argument("--arms", default="default_x10,std,std_x10,cvC,cvC_x10")
a = ap.parse_args()
b = mteb.get_benchmark("MTEB(eng, v2)")
tasks = [t for t in b.tasks if t.metadata.type == "Classification"]
if a.tasks:
    keep = set(a.tasks.split(",")); tasks = [t for t in tasks if t.metadata.name in keep]
for name in a.models.split(","):
    try:
        t0 = time.time(); meta = mteb.get_model_meta(name); base = mteb.get_model(name)
        cached = CachedEmbeddingWrapper(base, cache_path=f"{W}/emb_cache/{name.replace('/', '__')}")
        wanted = a.arms.split(",")
        for probe, mk in PROBES.items():
            for scale in (1.0, 10.0):
                tag = probe + ("" if scale == 1.0 else "_x10")
                if tag not in wanted: continue
                for t in tasks: t.evaluator_model = mk()
                m = Transformed(cached, meta, (lambda s: lambda e: e * s)(scale), "fix_" + tag)
                r = mteb.evaluate(m, tasks, cache=ResultCache(cache_path=f"{W}/rescore_results"),
                                  overwrite_strategy="always", show_progress_bar=False)
                for tr in r.task_results:
                    sc = tr.scores["test"]; en = [s for s in sc if s.get("hf_subset") in ("en", "default")] or sc
                    row = {"model": name, "arm": tag, "task": tr.task_name, "main": en[0]["main_score"],
                           "per_exp": [x.get("accuracy") for x in en[0].get("scores_per_experiment", [])]}
                    print(json.dumps(row), flush=True)
                    with open(a.out, "a") as f: f.write(json.dumps(row) + "\n")
        for t in tasks: t.evaluator_model = PROBES["default"]()
        print(f"# {name} done in {time.time()-t0:.0f}s", flush=True)
    except Exception as ex:
        print("# FAILED " + json.dumps({"model": name, "error": f"{type(ex).__name__}: {str(ex)[:300]}"}), flush=True)
