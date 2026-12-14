"""Recomputes the primary ranking result with the reference module (mteb_probe_scale.py) from data/ and
compares it with analysis/rank_report.json written by analyze_ranks.py."""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import mteb_probe_scale as m
W = os.environ.get("MPS_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
off = pd.read_csv(f"{W}/official_scores.csv").pivot_table(index="model", columns="task", values="score").dropna()
T7 = [t for t in off.columns if t != "ImdbClassification"]
rs = pd.DataFrame([json.loads(l) for l in open(f"{W}/rescore_unnormalized.jsonl")])
rs = rs[rs.arm.isin(["native", "unit"])].drop_duplicates(["model", "arm", "task"], keep="last")
nat = rs[rs.arm == "native"].pivot(index="model", columns="task", values="main")
uni = rs[rs.arm == "unit"].pivot(index="model", columns="task", values="main")
per = {(r.model, r.arm, r.task): np.array(r.per_exp) for r in rs.itertuples()}
norm = rs[rs.arm == "native"].groupby("model").native_mean_norm.mean()
done = [x for x in uni.index if x in off.index and all(pd.notna(uni.loc[x, t]) for t in T7) and not m.is_unit_length(norm[x])]
models = list(off.index); idx = {x: i for i, x in enumerate(models)}
o = m.task_mean(off[T7].values)
common = off[T7].copy()
for x in done:
    common.loc[x] = m.delta_corrected(off.loc[x, T7], uni.loc[x, T7], nat.loc[x, T7])
u = m.task_mean(common.values)
pairs = m.discordant_pairs(o, u)
rng = np.random.default_rng(m.BOOT_SEED)
boot = {idx[x]: m.bootstrap_mean_change([per[(x, "unit", t)] for t in T7], [per[(x, "native", t)] for t in T7], len(T7), rng=rng)
        for x in done}
own, passed = m.movers(o, u, np.array([x in done for x in models]))
mine = {"n_rescored_complete_7task": len(done), "kendall_tau_b": m.kendall_tau_b(o, u), "n_pairs_swapped": len(pairs),
        "n_pairs_swapped_robust": m.robust_swaps(o, pairs, boot), "n_models_moved_by_own_rescore": own,
        "n_models_moved_only_by_being_passed": passed, "max_abs_displacement": int(np.abs(m.ranks(o) - m.ranks(u)).max())}
rep = json.load(open(f"{W}/analysis/rank_report.json"))
saved = dict(rep["primary_7task_delta"], n_rescored_complete_7task=rep["n_rescored_complete_7task"])
for k, v in mine.items():
    same = abs(v - saved[k]) < 1e-12
    print(f"{k:38s} module {v!s:>20s}  saved {saved[k]!s:>20s}  {'IDENTICAL' if same else '*** DIFFERS ***'}")
