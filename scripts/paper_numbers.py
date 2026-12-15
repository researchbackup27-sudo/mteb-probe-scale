"""Write analysis/paper_numbers.tex, the LaTeX macros behind the numbers quoted in the text (standardised and
cross-validated probes, Polish task suite, reproduction counts, top-of-ranking audit), and print further quoted
values (Spearman p, risers, top-half ranks, IMDb token share). Reads saved outputs only."""
import json, os, csv
W = os.environ.get("MPS_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")); M = f"{W}/analysis"
f = json.load(open(f"{W}/analysis_fix/fix_report.json"))
p = json.load(open(f"{W}/analysis_pl/rank_report.json")); pr = p["primary_7task_delta"]
rows = list(csv.DictReader(open(f"{W}/analysis_pl/ranks_primary_7task_delta.csv")))
res = [r for r in rows if r["rescored"] == "True"]
down = sum(float(r["delta_rank"]) < 0 for r in res); up = sum(float(r["delta_rank"]) > 0 for r in res)  # delta_rank = official - unit rank
mac = {
 "fixStdMax": f"{f['invariance_std']['max_abs_pp']:.2f}", "fixDefMax": f"{f['invariance_official']['max_abs_pp']:.1f}",
 "fixDefMedAbs": f"{f['invariance_official']['median_abs_pp']:.2f}", "fixNinv": str(f['invariance_std']['n_models']),
 "fixNinvDef": str(f['invariance_official']['n_models']),
 "fixCost": f"{-f['cost']['std_minus_native_mean7_median_pp']:.2f}", "fixN": str(f['cost']['n_models']),
 "fixNbelow": str(f['cost']['n_std_below_native']),
 "fixCostLo": f"{f['cost']['std_minus_native_range'][0]:.2f}", "fixCostHi": f"{f['cost']['std_minus_native_range'][1]:.2f}",
 "fixVsUnit": f"{f['cost']['std_minus_unit_mean7_median_pp']:.2f}",
 "fixTauNU": f"{f['kendall_within_rescored']['native_vs_unit']:.3f}", "fixTauSU": f"{f['kendall_within_rescored']['std_vs_unit']:.3f}",
 "fixTauSN": f"{f['kendall_within_rescored']['std_vs_native']:.3f}",
 "nRescPL": str(p["n_rescored_complete_7task"]), "plPop": str(p["n_population"]),
 "plTau": f"{pr['kendall_tau_b']:.3f}", "plSwaps": f"{pr['n_pairs_swapped']:,}".replace(",", "{,}"),
 "plPairs": f"{pr['n_pairs_total']:,}".replace(",", "{,}"), "plRobust": str(pr["n_pairs_swapped_robust"]),
 "plOwn": str(pr["n_models_moved_by_own_rescore"]), "plPassed": str(pr["n_models_moved_only_by_being_passed"]),
 "plMaxMove": str(pr["max_abs_displacement"]), "plDown": str(down), "plUp": str(up),
 "plRepro": f"{100*p['repro_within_0.5pt']:.0f}", "plNoRepro": str(len(p["models_flagged_repro"])),
 "plMedChange": f"{p['H1_model_7task_mean_diff_pts']['median']:.2f}",
 "plDirectTau": f"{p['planv1_7task_direct']['kendall_tau_b']:.3f}", "plDirectSwaps": str(p['planv1_7task_direct']['n_pairs_swapped']),
}
cv = f.get("invariance_cvC")
if cv:
    import statistics as _st
    nat = {}
    for l in open(f"{W}/rescore_unnormalized.jsonl"):
        r = json.loads(l)
        if r["arm"] == "native": nat[(r["model"], r["task"])] = r["main"]
    cvs = {}
    for l in open(f"{W}/fixarms_pass2.jsonl"):
        r = json.loads(l)
        if r["arm"] == "cvC": cvs[(r["model"], r["task"])] = r["main"]
    dd = [(v - nat[k]) * 100 for k, v in cvs.items() if k in nat]
    mac.update({"cvN": str(cv["n_models"]), "cvInvMax": f"{cv['max_abs_pp']:.1f}", "cvInvMed": f"{cv['median_abs_pp']:.2f}",
                "cvMed": f"{_st.median(dd):.2f}", "cvLo": f"{min(dd):.1f}", "cvHi": f"{max(dd):.1f}"})
_en = {x["model"] for x in json.load(open(f"{W}/analysis/results_tables.json"))["models"]}
mac["plOverlap"] = str(len(set(pr["rescored_models"]) & _en)); mac["plUnitLike"] = str(len(p["unit_in_practice"]))
_px = json.load(open(f"{W}/analysis_pl_excl/rank_report.json")); _pxp = _px["primary_7task_delta"]
mac.update({"plxN": str(_px["n_rescored_complete_7task"]), "plxTau": f"{_pxp['kendall_tau_b']:.3f}", "plxSwaps": str(_pxp["n_pairs_swapped"]),
            "plxRobust": str(_pxp["n_pairs_swapped_robust"]), "plxMax": str(_pxp["max_abs_displacement"])})
_own05 = pr.get("n_models_own_score_changed_ge_0.5pt"); mac["plOwnHalf"] = str(_own05)
if "invariance_cvC_per_task" in f:
    _c = f["invariance_cvC_per_task"]
    mac.update({"cvToxMax": f"{_c['ToxicConversationsClassification']['max_abs_pp']:.1f}",
                "cvToxMed": f"{_c['ToxicConversationsClassification']['median_abs_pp']:.1f}",
                "cvBankMax": f"{_c['Banking77Classification']['max_abs_pp']:.2f}"})
def _offcounts(rescore, offcsv, models):
    import pandas as _pd
    _off = _pd.read_csv(offcsv).groupby(["model", "task"]).score.max(); _nat = {}
    for l in open(rescore):
        r = json.loads(l)
        if r["arm"] == "native": _nat[(r["model"], r["task"])] = r["main"]
    anyc = allc = 0
    for m in models:
        o = [abs(_nat[k] - _off[k]) > 0.005 for k in _nat if k[0] == m and k in _off and k[1] != "ImdbClassification"]
        anyc += any(o); allc += bool(o) and all(o)
    return anyc, allc
_en_models = [x["model"] for x in json.load(open(f"{W}/analysis/results_tables.json"))["models"]]
mac["enAnyOff"], mac["enAllOff"] = map(str, _offcounts(f"{W}/rescore_unnormalized.jsonl", f"{W}/official_scores.csv", _en_models))
mac["plAnyOff"], mac["plAllOff"] = map(str, _offcounts(f"{W}/rescore_pl.jsonl", f"{W}/official_scores_pl.csv", pr["rescored_models"]))
_ta = json.load(open(f"{W}/analysis/top_audit.json"))
for _k, _v in _ta.items():
    _s = _k.replace("top", "Top").replace("20", "Twenty").replace("50", "Fifty").replace("78", "Seventyeight")
    mac[f"ta{_s}Un"] = str(_v["unnormalised"]); mac[f"ta{_s}Big"] = str(_v["unnormalised_over_600M"])
    mac[f"ta{_s}Fail"] = str(_v["unnormalised_failed_to_load"]); mac[f"ta{_s}Code"] = str(_v["unnormalised_repository_code"])
    mac[f"ta{_s}Api"] = str(_v["api"]); mac[f"ta{_s}Unk"] = str(_v["unknown"])
tau = pr["kendall_tau_b"]
mac["plBand"] = "absent" if tau >= 0.99 else ("weak" if tau >= 0.97 else "present")
mac["plReproRule"] = "meets" if p["repro_within_0.5pt"] >= 0.8 else "falls below"
for t, d in f["cost_per_task_std_minus_native"].items():
    k = "".join(c for c in t.replace("Classification", "") if c.isalpha())
    mac[f"fixPT{k}"] = f"${d['median_pp']:+.2f}$".replace("+-", "-"); mac[f"fixPTn{k}"] = f"{d['n_negative']}/{d['n']}"
from scipy.stats import spearmanr as _sp
_ms = json.load(open(f"{W}/analysis/results_tables.json"))["models"]
_static = {"hotchpotch/bekko-static-embedding-v1", "minishlab/M2V_base_glove", "minishlab/M2V_base_glove_subword",
           "minishlab/M2V_base_output", "sentence-transformers/static-retrieval-mrl-en-v1",
           "sentence-transformers/static-similarity-mrl-multilingual-v1"}
_r1 = _sp([x["native_norm"] for x in _ms], [x["mean7_change_pp"] for x in _ms])
_ns = [x for x in _ms if x["model"] not in _static]
_r2 = _sp([x["native_norm"] for x in _ns], [x["mean7_change_pp"] for x in _ns])
mac.update({"rhoAll": f"{_r1.statistic:.2f}", "rhoAllP": f"{_r1.pvalue:.2f}", "rhoNS": f"{_r2.statistic:.2f}",
            "rhoNSP": f"{_r2.pvalue:.2f}", "nNS": str(len(_ns))})
import pandas as _pd2
_o2 = _pd2.read_csv(f"{W}/official_scores.csv").groupby(["model", "task"]).score.max(); _n2 = {}
for l in open(f"{W}/rescore_unnormalized.jsonl"):
    r = json.loads(l)
    if r["arm"] == "native": _n2[(r["model"], r["task"])] = r["main"]
_amz = 0
for x in _ms:
    _bad = {t for (mm, t) in _n2 if mm == x["model"] and t != "ImdbClassification" and abs(_n2[(mm, t)] - _o2[(mm, t)]) > 0.005}
    if _bad and _bad <= {"AmazonCounterfactualClassification", "ToxicConversationsClassification"}: _amz += 1
mac["enOffAmzTox"] = str(_amz)
_ap = f"{W}/analysis_alt/alt_report.json"
if os.path.exists(_ap):
    _a = json.load(open(_ap)); _F = _a["footings"]
    mac["altN"] = str(_a["n_subset"]); mac["altRes"] = str(_a["n_rescored"]); mac["altNorm"] = str(_a["n_normalized"])
    mac["altPairs"] = f"{_F['1.0']['n_pairs']:,}".replace(",", "{,}")
    if _a.get("normalized_repro_within_0.5pt") is not None:
        mac["altNormRepro"] = f"{100 * _a['normalized_repro_within_0.5pt']:.0f}"
        mac["altNormReproBank"] = f"{100 * _a['normalized_repro_by_task']['Banking77Classification']:.0f}"
        mac["altNormOffAny"] = str(_a["normalized_models_off_any_task"])
        mac["altNormShiftTask"] = f"{100 * _a['normalized_unit_max_task_shift']:.2f}"
        mac["altNormShiftMean"] = f"{100 * _a['normalized_unit_max_mean7_shift']:.2f}"
    for c, nm in (("0.1", "Tenth"), ("1.0", "Unit"), ("10.0", "Ten")):
        g = _F[c]
        mac[f"altTau{nm}"] = f"{g['kendall_tau_b']:.3f}"; mac[f"altSwap{nm}"] = f"{g['n_pairs_swapped']:,}".replace(",", "{,}")
        mac[f"altDown{nm}"] = str(g["rescored_down"]); mac[f"altUp{nm}"] = str(g["rescored_up"])
        mac[f"altMax{nm}"] = str(g["max_abs_move"])
        if "rescored_same_direction_as_unit" in g: mac[f"altSame{nm}"] = str(g["rescored_same_direction_as_unit"])
        if g.get("median_mean7_change_rescored") is not None: mac[f"altMedRes{nm}"] = f"{abs(100 * g['median_mean7_change_rescored']):.2f}"
        if g.get("normalized_loss_q75") is not None:
            mac[f"altLossQ{nm}"] = f"{100 * g['normalized_loss_q75']:.1f}"; mac[f"altLossMax{nm}"] = f"{100 * g['normalized_loss_max']:.1f}"
        if g.get("median_mean7_change_normalized") is not None: mac[f"altMedNorm{nm}"] = f"{abs(100 * g['median_mean7_change_normalized']):.2f}"
with open(f"{M}/paper_numbers.tex", "w") as o:
    o.write("% generated by scripts/paper_numbers.py from saved outputs\n")
    for k, v in mac.items(): o.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(open(f"{M}/paper_numbers.tex").read())

# further numbers quoted in the text
import statistics as _st
from scipy.stats import spearmanr
_rt = json.load(open(f"{W}/analysis/results_tables.json"))
_ms = _rt["models"]
_rho = spearmanr([x["native_norm"] for x in _ms], [x["mean7_change_pp"] for x in _ms])
_up = [x["model"] for x in _ms if x["rank_unit"] < x["rank_official"]]
_top = [x for x in _ms if x["rank_official"] <= 127]
_tok = json.load(open(f"{W}/token_lengths_linq.json"))
_n = {t: v["test"]["n"] * v["test"]["mean_tok"] for t, v in _tok.items() if "test" in v}
print(f"Spearman native length vs seven-task change: rho {_rho.statistic:.2f}, p {_rho.pvalue:.3f}")
print(f"models that rise at unit length ({len(_up)}): {_up}")
print(f"re-scored models in the official top half: ranks {min(x['rank_official'] for x in _top)} to {max(x['rank_official'] for x in _top)}")
print(f"IMDb share of English test tokens: {_n.get('ImdbClassification', 0) / sum(_n.values()):.3f}")
