"""Token lengths (Linq-Embed-Mistral tokenizer) of every text in the English test split and train split of the
8 MTEB(eng, v2) classification tasks. Tokenizer only, no model weights."""
import json, sys, warnings, numpy as np, mteb
from transformers import AutoTokenizer
warnings.filterwarnings("ignore")
from huggingface_hub import snapshot_download
snap = snapshot_download("Linq-AI-Research/Linq-Embed-Mistral", allow_patterns=["tokenizer*", "special_tokens_map.json"])
tok = AutoTokenizer.from_pretrained(snap)
b = mteb.get_benchmark("MTEB(eng, v2)")
out = {}
for t in [t for t in b.tasks if t.metadata.type == "Classification"]:
    t.load_data()
    ds = t.dataset
    sub = ds["en"] if "en" in ds else (ds["default"] if "default" in ds else ds)
    row = {}
    for split in ("train", "test"):
        if split not in sub: continue
        texts = list(sub[split]["text"])
        n = np.array([len(x) for x in tok(texts, add_special_tokens=True)["input_ids"]])
        row[split] = {"n": int(len(n)), "max_tok": int(n.max()), "p99_tok": int(np.percentile(n, 99)), "mean_tok": float(n.mean()),
                      "n_over_2048": int((n > 2048).sum()), "n_over_4096": int((n > 4096).sum())}
    out[t.metadata.name] = row
    print(t.metadata.name, json.dumps(row), flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
