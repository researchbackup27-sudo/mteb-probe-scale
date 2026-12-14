# Load official MTEB(pol, v1) classification scores from the shallow results clone.
import os
import json, sys, warnings, pandas as pd, mteb
from mteb.cache import ResultCache
warnings.filterwarnings("ignore")
W = os.environ.get("MPS_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
b = mteb.get_benchmark("MTEB(pol, v1)")
tasks = [t for t in b.tasks if t.metadata.type == "Classification"]
c = ResultCache(cache_path=os.path.join(W, "mteb_cache"))
res = c.load_results(tasks=tasks, require_model_meta=False, include_remote=True, only_main_score=True)
rows = []
for mr in res.model_results:
    for tr in mr.task_results:
        try:
            s = tr.get_score(splits=["test"], languages=["pol"])
        except Exception as e:
            continue
        rows.append({"model": mr.model_name, "revision": mr.model_revision, "task": tr.task_name, "score": s})
df = pd.DataFrame(rows)
df.to_csv(sys.argv[1], index=False)
wide = df.groupby(["model", "task"]).score.max().unstack()
full = wide.dropna()
print("models with any eng-v2 classification result:", wide.shape[0])
print("models with all", len(tasks), "tasks:", full.shape[0])
