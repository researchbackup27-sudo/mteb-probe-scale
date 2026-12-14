"""Second implementation of the MTEB classification probe.
Does NOT call mteb's evaluate(), evaluator, undersampler or cache wrapper. It:
  - reads cached embeddings directly (vectors.npy + index.json keyed by sha256(text)),
  - re-implements the undersampling (np.random.RandomState(42) shuffle of the previous permutation, first k per label),
  - fits sklearn LogisticRegression(max_iter=100, random_state=42) per experiment, accuracy on the test split,
  - computes native and unit-norm scores per experiment.
Task data (texts/labels) are loaded with mteb's task loader only (the data are not what is being checked).
Usage: indep_probe.py OUT_JSONL MODEL_DIR_NAME[,...]  (directory names under data/emb_cache)"""
import os
import hashlib, json, sys, warnings
import numpy as np, mteb
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings("ignore")
W = os.environ.get("MPS_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
T7 = ["Banking77Classification", "MTOPDomainClassification", "MassiveIntentClassification", "MassiveScenarioClassification",
      "ToxicConversationsClassification", "TweetSentimentExtractionClassification", "AmazonCounterfactualClassification"]

def load_cache(model_dir, task):
    d = f"{W}/emb_cache/{model_dir}/{task}"
    idx = json.load(open(f"{d}/index.json"))
    dim = int(open(f"{d}/dimension").read().strip())
    vec = np.fromfile(f"{d}/vectors.npy", dtype=np.float32)
    vec = vec[: (len(vec) // dim) * dim].reshape(-1, dim)
    return idx, vec

def lookup(idx, vec, texts):
    rows = [idx[hashlib.sha256(t.encode()).hexdigest()] for t in texts]
    return np.asarray(vec[rows], dtype=np.float32)  # mteb passes float32 to the probe

def draws(labels, k, n_exp, seed=42):
    perm = None; out = []
    for _ in range(n_exp):
        perm = list(range(len(labels))) if perm is None else perm
        np.random.RandomState(seed).shuffle(perm)
        cnt, sel, target = {}, [], len(set(labels)) * k
        for i in perm:
            if cnt.get(labels[i], 0) < k:
                sel.append(i); cnt[labels[i]] = cnt.get(labels[i], 0) + 1
                if len(sel) == target: break
        out.append(sel)
    return out

def unit(x):
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)

tasks = {t.metadata.name: t for t in mteb.get_benchmark("MTEB(eng, v2)").tasks if t.metadata.name in T7}
data = {}
for name, t in tasks.items():
    t.load_data(); ds = t.dataset
    sub = ds["en"] if "en" in ds else (ds["default"] if "default" in ds else ds)
    data[name] = (list(sub["train"]["text"]), list(sub["train"]["label"]), list(sub["test"]["text"]), np.array(sub["test"]["label"]),
                  t.samples_per_label, t.n_experiments)
for model_dir in sys.argv[2].split(","):
    for name in T7:
        try:
            idx, vec = load_cache(model_dir, name)
        except FileNotFoundError:
            continue
        tr_x, tr_y, te_x, te_y, k, n_exp = data[name]
        sels = draws(tr_y, k, n_exp)
        try:
            Xte = lookup(idx, vec, te_x)
            for arm, f in (("native", lambda z: z), ("unit", unit)):
                accs = []
                for sel in sels:
                    Xtr = f(lookup(idx, vec, [tr_x[i] for i in sel])); ytr = [tr_y[i] for i in sel]
                    clf = LogisticRegression(max_iter=100, random_state=42).fit(Xtr, ytr)
                    accs.append(float((clf.predict(f(Xte)) == te_y).mean()))
                row = {"model_dir": model_dir, "arm": arm, "task": name, "main": float(np.mean(accs)), "per_exp": accs}
                print(json.dumps(row), flush=True)
                with open(sys.argv[1], "a") as fh: fh.write(json.dumps(row) + "\n")
        except KeyError as e:
            print(json.dumps({"model_dir": model_dir, "task": name, "error": f"text missing from cache: {str(e)[:40]}"}), flush=True)
