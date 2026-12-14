"""Re-score MTEB(eng, v2) classification under information-preserving transforms of the embeddings.

Runs mteb's own evaluation (same prompts, splits, undersampling, seeds) through a thin wrapper:
the model is encoded once (CachedEmbeddingWrapper, embeddings saved to disk), then each arm applies a transform
to the embeddings before the unchanged logistic-regression probe sees them.
Arms: native (identity), unit (L2 norm 1), and global scales c * x.
Usage: rescore.py OUT_JSONL MODEL[,MODEL...] [--tasks T1,T2] [--scales 0.1,10]
"""
import os
import argparse, copy, json, sys, time, warnings
import numpy as np, mteb
from mteb.cache import ResultCache
from mteb.models.cache_wrappers import CachedEmbeddingWrapper
warnings.filterwarnings("ignore")
ROOT = os.environ.get("MPS_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))

class Transformed:
    def __init__(self, inner, meta, fn, tag):
        self._inner, self._fn = inner, fn
        self.mteb_model_meta = meta.model_copy(update={"name": f"{meta.name}__{tag}"})
    def encode(self, inputs, **kw):
        e = np.asarray(self._inner.encode(inputs, **kw), dtype=np.float32)
        return self._fn(e)
    # Only the EncoderProtocol surface; no generic delegation (it would expose search/index too).
    def similarity(self, a, b):
        return self._inner.similarity(a, b)
    def similarity_pairwise(self, a, b):
        return self._inner.similarity_pairwise(a, b)

def unit(e):
    return e / np.clip(np.linalg.norm(e, axis=1, keepdims=True), 1e-12, None)

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("models")
ap.add_argument("--tasks", default=None); ap.add_argument("--scales", default="")
ap.add_argument("--batch-size", type=int, default=None)
ap.add_argument("--max-seq-length", type=int, default=None)
ap.add_argument("--benchmark", default="MTEB(eng, v2)")
ap.add_argument("--subset", default="en")
a = ap.parse_args()
b = mteb.get_benchmark(a.benchmark)
tasks = [t for t in b.tasks if t.metadata.type == "Classification"]
if a.tasks:
    keep = set(a.tasks.split(",")); tasks = [t for t in tasks if t.metadata.name in keep]
arms = [("native", lambda e: e), ("unit", unit)] + [(f"x{c}", (lambda c: lambda e: e * c)(float(c))) for c in a.scales.split(",") if c]
def run_model(name):
    t0 = time.time()
    meta = mteb.get_model_meta(name)
    base = mteb.get_model(name, **({"max_seq_length": a.max_seq_length} if a.max_seq_length else {}))
    eff = getattr(getattr(base, "model", None), "max_seq_length", None)
    print(f"# {name} effective max_seq_length={eff}", flush=True)
    cached = CachedEmbeddingWrapper(base, cache_path=f"{ROOT}/emb_cache/{name.replace('/', '__')}")
    norms = {}
    for tag, fn in arms:
        def fn_rec(e, fn=fn, tag=tag):
            if tag == "native": norms.setdefault("n", []).append(float(np.linalg.norm(e, axis=1).mean()))
            return fn(e)
        m = Transformed(cached, meta, fn_rec, tag)
        r = mteb.evaluate(m, tasks, cache=ResultCache(cache_path=f"{ROOT}/rescore_results"),
                          overwrite_strategy="always", show_progress_bar=False, raise_error=True,
                          encode_kwargs=({"batch_size": a.batch_size} if a.batch_size else None))
        for tr in r.task_results:
            sc = tr.scores["test"]
            en = [s for s in sc if s.get("hf_subset") == a.subset] or [s for s in sc if s.get("hf_subset") == "default"] or sc
            row = {"model": name, "arm": tag, "task": tr.task_name, "main": en[0]["main_score"],
                   "per_exp": [x.get("accuracy") for x in en[0].get("scores_per_experiment", [])],
                   "native_mean_norm": float(np.mean(norms.get("n", [np.nan])))}
            print(json.dumps(row), flush=True)
            with open(a.out, "a") as f: f.write(json.dumps(row) + "\n")
    print(f"# {name} done in {time.time()-t0:.0f}s", flush=True)

for name in a.models.split(","):
    try:
        run_model(name)
    except Exception as ex:  # log and continue; failures are reported, not hidden
        msg = {"model": name, "error": f"{type(ex).__name__}: {str(ex)[:300]}"}
        print("# FAILED " + json.dumps(msg), flush=True)
        with open(a.out.replace(".jsonl", "_failures.jsonl"), "a") as f: f.write(json.dumps(msg) + "\n")
