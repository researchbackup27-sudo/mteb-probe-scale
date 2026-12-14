"""Results figures from saved outputs only (no model is run here). Vector PDF + 600 dpi PNG.
Palette (validated with the dataviz validator, light mode): official/native = orange #f47230,
common footing (unit) = aqua #00b894, standardised probe = violet #6a4ce2, models/neutral = blue #257de0,
rank direction: up = blue #257de0, down = red #ec4647. Every coloured mark also carries a label or legend."""
import json
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

W = os.environ.get("MPS_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
OUT = os.environ.get("MPS_FIGURES", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures"))
os.makedirs(OUT, exist_ok=True)
ORANGE, AQUA, VIOLET, BLUE, RED, GREY = "#f47230", "#00b894", "#6a4ce2", "#257de0", "#ec4647", "#9a9a9a"
T7 = ["Banking77Classification", "MTOPDomainClassification", "MassiveIntentClassification",
      "MassiveScenarioClassification", "ToxicConversationsClassification",
      "TweetSentimentExtractionClassification", "AmazonCounterfactualClassification"]
SHORT = {"Banking77Classification": "Banking77", "MTOPDomainClassification": "MTOPDomain",
         "MassiveIntentClassification": "MassiveIntent", "MassiveScenarioClassification": "MassiveScenario",
         "ToxicConversationsClassification": "ToxicConv.", "TweetSentimentExtractionClassification": "TweetSentiment",
         "AmazonCounterfactualClassification": "AmazonCF"}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#555555",
                     "axes.linewidth": 0.6, "xtick.color": "#333333", "ytick.color": "#333333",
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "pdf.fonttype": 42})


def save(fig, name):
    for ext, kw in (("pdf", {}), ("png", {"dpi": 600})):
        fig.savefig(f"{OUT}/{name}.{ext}", bbox_inches="tight", facecolor="white", **kw)
    plt.close(fig)
    print("saved", name)


def jsonl(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


def rescore_frame(path):
    rs = pd.DataFrame(jsonl(path))
    rs = rs[rs.arm.isin(["native", "unit"])].drop_duplicates(["model", "arm", "task"], keep="last")
    nat = rs[rs.arm == "native"].pivot(index="model", columns="task", values="main")
    uni = rs[rs.arm == "unit"].pivot(index="model", columns="task", values="main")
    norm = rs[rs.arm == "native"].groupby("model").native_mean_norm.mean()
    rep = f"{W}/analysis/rank_report.json"
    if "unnormalized" in path and os.path.exists(rep):  # models that are unit-length in practice are not re-scored
        drop = set(json.load(open(rep)).get("unit_in_practice", []))
        nat, uni = nat.drop(index=[m for m in drop if m in nat.index]), uni.drop(index=[m for m in drop if m in uni.index])
    return nat, uni, norm


def fig_score_change(nat, uni, tasks, name, short=SHORT):
    done = [m for m in uni.index if all(t in uni.columns and pd.notna(uni.loc[m, t]) and pd.notna(nat.loc[m, t]) for t in tasks)]
    fig, ax = plt.subplots(figsize=(3.5, 0.32 * (len(tasks) + 1) + 0.6))
    rows = tasks + ["__mean__"]
    rng = np.random.default_rng(0)
    for i, t in enumerate(rows):
        d = (np.array([np.mean([uni.loc[m, x] - nat.loc[m, x] for x in tasks]) for m in done]) if t == "__mean__"
             else np.array([uni.loc[m, t] - nat.loc[m, t] for m in done])) * 100
        y = len(rows) - 1 - i
        ax.scatter(d, y + rng.uniform(-0.18, 0.18, len(d)), s=9, color=BLUE, alpha=0.75, linewidths=0, zorder=3)
        ax.plot([np.median(d)] * 2, [y - 0.32, y + 0.32], color="#222222", lw=1.6, zorder=4)
    ax.axvline(0, color=GREY, lw=0.8, zorder=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([("Mean of tasks" if t == "__mean__" else short.get(t, t)) for t in rows][::-1])
    ax.set_xlabel("Unit length minus native score (percentage points)")
    ax.grid(axis="x")
    ax.set_title(f"{len(done)} re-scored models; black bar = median", fontsize=7, color="#444444", loc="right")
    save(fig, name)


def fig_rank_slope(csv, name, title_left="Official", title_right="Common footing", n_label=8):
    if not os.path.exists(csv):
        print("missing", csv); return
    tab = pd.read_csv(csv, index_col=0)
    r = tab[tab.rescored]
    fig, ax = plt.subplots(figsize=(3.5, 4.6))
    for m, row in r.iterrows():
        up = row.rank_unit < row.rank_official
        col = BLUE if up else (RED if row.rank_unit > row.rank_official else GREY)
        ax.plot([0, 1], [row.rank_official, row.rank_unit], color=col, lw=0.9, alpha=0.85)
        ax.scatter([0, 1], [row.rank_official, row.rank_unit], s=8, color=col, zorder=3, linewidths=0)
    movers = r.assign(absd=(r.rank_official - r.rank_unit).abs()).sort_values("absd", ascending=False).head(n_label)
    movers = movers.sort_values("rank_unit")
    gap = max(len(tab) / 30.0, 3.0)  # minimum vertical spacing between labels, in rank units
    ys, last = [], -1e9
    for _, row in movers.iterrows():
        y = max(row.rank_unit, last + gap)
        ys.append(y)
        last = y
    for (m, row), y in zip(movers.iterrows(), ys):
        ax.plot([1.0, 1.035], [row.rank_unit, y], color="#bbbbbb", lw=0.4)
        ax.text(1.04, y, m.split("/")[-1][:28] + f" ({int(row.rank_official)}→{int(row.rank_unit)})",
                va="center", fontsize=5.8, color="#222222")
    ax.invert_yaxis()
    ax.set_xlim(-0.15, 1.9)
    ax.set_xticks([0, 1]); ax.set_xticklabels([title_left, title_right])
    ax.set_ylabel(f"Rank among {len(tab)} models (1 = best)")
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", length=0)
    ax.plot([], [], color=BLUE, label="moves up"); ax.plot([], [], color=RED, label="moves down")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=2, fontsize=6.5)
    save(fig, name)


def fig_scale_curves(path, name):
    rows = jsonl(path)
    if not rows:
        print("missing", path); return
    df = pd.DataFrame(rows)
    keep = json.load(open(f"{W}/analysis/scale_sweep_summary_rescored.json"))["models"]  # re-scored models with all 7 tasks
    df = df[df.model_dir.str.replace("__", "/", n=1).isin(keep)]
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.6), sharex=True)
    for ax, t in zip(axes.flat, T7 + ["__mean__"]):
        if t == "__mean__":
            d = df.groupby(["model_dir", "scale"]).main.mean().unstack()
            title = "Mean of tasks"
        else:
            d = df[df.task == t].pivot(index="model_dir", columns="scale", values="main")
            title = SHORT[t]
        d = d.dropna()
        rel = (d.sub(d[1.0], axis=0)) * 100
        xs = np.array(rel.columns, dtype=float)
        for _, row in rel.iterrows():
            ax.plot(xs, row.values, color=BLUE, lw=0.4, alpha=0.25)
        ax.plot(xs, rel.median().values, color=AQUA, lw=2.0, label="median")
        ax.axhline(0, color=GREY, lw=0.7)
        ax.axvline(1.0, color=ORANGE, lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_title(title, fontsize=8)
        ax.set_ylim(max(rel.values.min() - 2, -40), rel.values.max() + 2)
        ax.grid(axis="y")
    fig.supxlabel("Scale factor applied to unit-length vectors (log scale)", fontsize=8, y=0.02)
    fig.supylabel("Change vs. unit length (percentage points)", fontsize=8, x=0.005)
    axes[0, 0].legend(frameon=False, fontsize=6.5, loc="lower right")
    fig.text(0.995, -0.03, f"thin lines: {df.model_dir.nunique()} models; dashed: unit length; y-axis floored at -40 pp",
             ha="right", fontsize=6, color="#444444")
    fig.tight_layout()
    save(fig, name)


def fig_invariance(path, nat_path, name):
    fx = pd.DataFrame(jsonl(path))
    if fx.empty:
        print("missing", path); return
    nat, _, _ = rescore_frame(nat_path)
    piv = fx.pivot_table(index=["model", "task"], columns="arm", values="main")
    piv["default"] = [nat.loc[m, t] if (m in nat.index and t in nat.columns) else np.nan for m, t in piv.index]
    keep = {x["model"] for x in json.load(open(f"{W}/analysis/results_tables.json"))["models"]}  # the re-scored models
    piv = piv[[m in keep for m, t in piv.index]]
    fig, axes = plt.subplots(1, 2, figsize=(5.4, 2.7), sharex=True, sharey=True)
    for ax, (a, b, col, lab) in zip(axes, [("default", "default_x10", ORANGE, "Official probe"),
                                         ("std", "std_x10", VIOLET, "Standardised probe")]):
        if a not in piv or b not in piv:
            continue
        p = piv[[a, b]].dropna() * 100
        ax.scatter(p[a], p[b], s=7, color=col, alpha=0.7, linewidths=0)
        lo, hi = p.values.min() - 2, p.values.max() + 2
        ax.plot([lo, hi], [lo, hi], color=GREY, lw=0.8)
        ax.set_title(lab, fontsize=8)
        ax.set_xlabel("Score, embeddings as given (%)")
        mx = np.abs(p[b] - p[a]).max()
        ax.text(0.03, 0.97, f"max |difference| = {mx:.2f} pp\n{len(p)} model-task pairs", transform=ax.transAxes,
                va="top", fontsize=6.5, color="#333333")
    axes[0].set_ylabel("Score, embeddings × 10 (%)")
    fig.tight_layout()
    save(fig, name)


def fig_norm_change(nat, uni, norm, tasks, name):
    done = [m for m in uni.index if all(t in uni.columns and pd.notna(uni.loc[m, t]) and pd.notna(nat.loc[m, t]) for t in tasks)]
    x = np.array([norm[m] for m in done])
    y = np.array([np.mean([uni.loc[m, t] - nat.loc[m, t] for t in tasks]) for m in done]) * 100
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    ax.scatter(x, y, s=12, color=BLUE, alpha=0.8, linewidths=0)
    ax.axhline(0, color=GREY, lw=0.7)
    ax.set_xscale("log")
    ax.set_xlabel("Mean native embedding length (log scale)")
    ax.set_ylabel("Unit minus native, mean of tasks (pp)")
    ax.grid(True)
    save(fig, name)


if __name__ == "__main__":
    nat, uni, norm = rescore_frame(f"{W}/rescore_unnormalized.jsonl")
    fig_score_change(nat, uni, T7, "fig3_score_change")
    fig_rank_slope(f"{W}/analysis/ranks_primary_7task_delta.csv", "fig4_rank_slope")
    fig_scale_curves(f"{W}/scale_sweep_all.jsonl", "fig5_scale_curves")
    fig_invariance(f"{W}/fixarms_pass1.jsonl", f"{W}/rescore_unnormalized.jsonl", "fig6_invariance")
    fig_norm_change(nat, uni, norm, T7, "figA1_norm_change")
    if os.path.exists(f"{W}/analysis_pl/ranks_primary_7task_delta.csv"):
        fig_rank_slope(f"{W}/analysis_pl/ranks_primary_7task_delta.csv", "fig7_polish_slope")
