"""Scale sweep on cached embeddings: score of the official probe (LogisticRegression(max_iter=100), C=1) when every
unit-length embedding is multiplied by c, for c in SCALES. Re-uses the independent probe implementation
(indep_probe.py), whose unit-length scores match the benchmark's pipeline exactly. CPU only.
Usage: scale_sweep.py OUT_JSONL MODEL_DIR[,MODEL_DIR...] [SCALES]"""
import os
import json
import sys
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
W = os.environ.get("MPS_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "indep_probe.py")).read().split("tasks = {t.metadata.name")[0]
ns = {}
exec(src, ns)  # load_cache, lookup, draws, unit, T7 (no execution of the main loop)
import mteb  # noqa: E402

SCALES = [0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
if len(sys.argv) > 3: SCALES = [float(x) for x in sys.argv[3].split(",")]  # optional subset of scales
tasks = {t.metadata.name: t for t in mteb.get_benchmark("MTEB(eng, v2)").tasks if t.metadata.name in ns["T7"]}
data = {}
for name, t in tasks.items():
    t.load_data()
    ds = t.dataset
    sub = ds["en"] if "en" in ds else (ds["default"] if "default" in ds else ds)
    data[name] = (list(sub["train"]["text"]), list(sub["train"]["label"]), list(sub["test"]["text"]),
                  np.array(sub["test"]["label"]), t.samples_per_label, t.n_experiments)
for model_dir in sys.argv[2].split(","):
    for name in ns["T7"]:
        try:
            idx, vec = ns["load_cache"](model_dir, name)
            tr_x, tr_y, te_x, te_y, k, n_exp = data[name]
            sels = ns["draws"](tr_y, k, n_exp)
            Xte = ns["unit"](ns["lookup"](idx, vec, te_x))
            Xtr = [(ns["unit"](ns["lookup"](idx, vec, [tr_x[i] for i in sel])), [tr_y[i] for i in sel]) for sel in sels]
        except (FileNotFoundError, KeyError):
            continue
        for c in SCALES:
            accs = [float((LogisticRegression(max_iter=100, random_state=42).fit(X * c, y).predict(Xte * c) == te_y).mean())
                    for X, y in Xtr]
            row = {"model_dir": model_dir, "task": name, "scale": c, "main": float(np.mean(accs)), "per_exp": accs}
            with open(sys.argv[1], "a") as fh:
                fh.write(json.dumps(row) + "\n")
        print(model_dir, name, "done", flush=True)
