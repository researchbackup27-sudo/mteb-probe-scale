# mteb-probe-scale

Code for:

**Vector length shifts MTEB classification rankings under a fixed-penalty probe**

## Contents

- `mteb_probe_scale.py`: the methods of the paper in one module: the benchmark's few-shot training
  draws, the official logistic-regression probe and the rescaling identity, the native and
  unit-length footings, the standardised probe, the measured length check, the reproduction check,
  the delta correction, the seven-task ranking, Kendall's tau_b and discordant pairs, own-score
  movers and passed models, the stability of swaps under resampling of the draws, the per-task
  Wilcoxon tests with Holm correction and the rank-biserial correlation, the effect classes and the
  scale sweep.
- `demo.py`: runs the whole pipeline on synthetic embeddings from a population of models with
  different output lengths, then checks the implementation (closed forms against loops, scipy or a
  worked example, the rescaling identity with a negative control). Needs no
  MTEB data, downloads nothing and finishes in a few seconds on a CPU.
- `scripts/`: the scripts behind the paper's numbers and figures.
  - `official_scores.py`, `official_scores_pl.py`: official classification scores from a clone of
    the MTEB results repository.
  - `norm_audit.py`, `norm_audit_pl.py`: whether each model's output reaches the probe normalised.
  - `rescore.py`: re-scores a model through the benchmark's own evaluation with its vectors
    unchanged, at unit length, or multiplied by a constant; embeddings are cached on disk.
  - `fixarms.py`: the standardised probe and the cross-validated probe, at x1 and x10.
  - `indep_probe.py`, `indep_ranks.py`: the second implementation of the probe and of the ranking
    statistics, reading the cached vectors directly.
  - `analyze_ranks.py`, `analyze_ranks_excl3.py`, `analyze_ranks_pl.py`: rankings, tau_b,
    swaps, stability of swaps and per-task tests (English, English without the three
    non-reproducing models, Polish).
  - `analyze_ranks_pl_excl.py`: the Polish ranking without the models that do not reproduce.
  - `top_audit.py`: normalisation status of the top of the official ranking.
  - `imported_scores.py`: official scores imported from model cards, and the ranking without those models.
  - `analyze_large.py`: ten models above 600 million parameters: whether each official score matches raw or
    unit-length vectors, and the rank under each. Their scores (`data/rescore_large.jsonl`) were computed on
    NVIDIA T4 GPUs with the arms of `rescore.py` and `fixarms.py`, in half precision except for stella_en_1.5B_v5.
  - `alt_footings.py`: rankings at 0.1, 1 and 10 times unit length on the models encoded for this check
    (the re-scored models and the normalised models in `data/rescore_normalized.jsonl`).
  - `paper_numbers.py`: the numbers quoted in the text, as LaTeX macros.
  - `results_tables.py`, `repro_tophalf.py`, `analyze_fix.py`, `scale_sweep.py`, `sweep_summary.py`,
    `release_versions.py`, `token_lengths.py`: the remaining tables and checks.
  - `make_results_figs.py`: the result figures.
  - `module_check.py`: recomputes the primary ranking result with `mteb_probe_scale.py` and compares
    it with the saved report.
- `data/`: the saved outputs the analysis scripts read (official scores, audits, per-draw scores of
  every re-scored model, the models that failed to load, IMDb token counts, fix-arm and sweep scores, the normalised models encoded for the check at other common lengths, and the analysis outputs). The embedding cache
  is not part of the release.

```
pip install -r requirements.txt
python demo.py
```

The analysis scripts read and write `data/` (override with `MPS_DATA`); figures go to `figures/` (override
with `MPS_FIGURES`). To regenerate everything from the saved outputs, run from the repository root:

```
python scripts/analyze_ranks.py data/rescore_unnormalized.jsonl
python scripts/analyze_ranks_excl3.py data/rescore_unnormalized.jsonl
python scripts/analyze_ranks_pl.py data/rescore_pl.jsonl
python scripts/analyze_ranks_pl_excl.py data/rescore_pl.jsonl
python scripts/results_tables.py
python scripts/repro_tophalf.py
python scripts/sweep_summary.py
python scripts/analyze_fix.py
python scripts/top_audit.py
python scripts/imported_scores.py
python scripts/analyze_large.py
python scripts/alt_footings.py
python scripts/indep_ranks.py
python scripts/paper_numbers.py
python scripts/make_results_figs.py
python scripts/module_check.py
```

`indep_ranks.py` uses the embedding cache when present and `data/indep_mean_norms.csv` otherwise. The
encoding scripts (`rescore.py`, `fixarms.py`, `indep_probe.py`, `scale_sweep.py`) write and read the embedding
cache under `data/emb_cache/`; scripts that produce a file take its path as the first argument. Re-scoring a model
(`python scripts/rescore.py out.jsonl <model> --tasks <task>`) downloads the model and the task data through
`mteb`; for the Polish tasks add `--benchmark "MTEB(pol, v1)" --subset pl`. `release_versions.py` reads a local
clone of the results repository (set `MTEB_RESULTS`).

## Datasets

All tasks are public and are loaded through the `mteb` package (release 2.28.6): the classification
tasks of MTEB(eng, v2) (Muennighoff et al., 2023; Enevoldsen et al., 2025) and of MTEB(pol, v1)
(Poswiata et al., 2026). Official scores come from https://github.com/embeddings-benchmark/results.
