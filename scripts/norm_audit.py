# Classify each fully-scored MTEB(eng, v2) classification model: does its output reach the probe L2-normalized?
# Evidence order: (1) closed API -> "api"; (2) sentence-transformers loader -> HF modules.json has a Normalize module?;
# (3) custom wrapper -> does the wrapper source normalize?  Network: HF Hub public file reads only.
import os
import json, inspect, sys, warnings, urllib.request, pandas as pd, mteb
warnings.filterwarnings("ignore")
W = os.environ.get("MPS_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
df = pd.read_csv(os.path.join(W, "official_scores.csv"))
wide = df.groupby(["model", "task"]).score.max().unstack().dropna()
out = []
def hf_modules(repo, rev):
    for r in ([rev] if rev and rev not in ("external", "no_revision_available") else []) + ["main"]:
        try:
            url = f"https://huggingface.co/{repo}/resolve/{r}/modules.json"
            return json.load(urllib.request.urlopen(url, timeout=20))
        except Exception:
            continue
    return None
for name in wide.index:
    row = {"model": name}
    try:
        m = mteb.get_model_meta(name)
    except Exception:
        row.update(status="no_meta"); out.append(row); continue
    row.update(open_weights=m.open_weights, n_params=m.n_parameters, loader=getattr(m.loader, "__name__", str(m.loader)))
    if not m.open_weights:
        row["status"] = "api"; out.append(row); continue
    mods = hf_modules(name, m.revision)
    has_norm = None if mods is None else any("Normalize" in x.get("type", "") for x in mods)
    row["st_modules_normalize"] = has_norm
    src = ""
    try:
        src = inspect.getsource(sys.modules[m.loader.__module__])
    except Exception:
        pass
    wrapper_norm = any(k in src for k in ("normalize_embeddings=True", "F.normalize", "functional.normalize", "normalize(", "np.linalg.norm"))
    st_loader = "SentenceTransformer" in row["loader"]
    if st_loader:
        row["status"] = "normalized" if has_norm else ("unnormalized" if has_norm is False else "unknown")
    else:
        row["wrapper_normalizes"] = wrapper_norm
        row["status"] = "normalized?" if wrapper_norm else ("unnormalized?" if has_norm is False else "unknown")
    out.append(row)
    print(json.dumps(row, default=str), flush=True)
pd.DataFrame(out).to_csv(sys.argv[1], index=False)
print(pd.DataFrame(out).status.value_counts().to_string())
