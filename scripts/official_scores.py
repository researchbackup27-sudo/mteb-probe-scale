# Load official MTEB(eng, v2) classification scores from the shallow results clone.
import os
import json, sys, warnings, pandas as pd, mteb
from mteb.cache import ResultCache
warnings.filterwarnings("ignore")
W = os.environ.get("MPS_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
b = mteb.get_benchmark("MTEB(eng, v2)")
tasks = [t for t in b.tasks if t.metadata.type == "Classification"]
# score only the subsets the benchmark ranks on (AmazonCounterfactual: en, not the mean of en and en-ext)
subsets = {t.metadata.name: set(t.hf_subsets) for t in tasks}
c = ResultCache(cache_path=os.path.join(W, "mteb_cache"))
res = c.load_results(tasks=tasks, require_model_meta=False, include_remote=True, only_main_score=True)
rows = []
for mr in res.model_results:
    for tr in mr.task_results:
        try:
            vals = [x["main_score"] for x in tr.scores["test"] if x["hf_subset"] in subsets[tr.task_name]]
            s = sum(vals) / len(vals)
        except Exception as e:
            continue
        rows.append({"model": mr.model_name, "revision": mr.model_revision, "task": tr.task_name, "score": s})
df = pd.DataFrame(rows)
df.to_csv(sys.argv[1], index=False)
wide = df.groupby(["model", "task"]).score.max().unstack()
full = wide.dropna()
print("models with any eng-v2 classification result:", wide.shape[0])
print("models with all", len(tasks), "tasks:", full.shape[0])
