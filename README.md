# Theory-Guided ML for the Temperature-Growth Damage Surface — Reproducibility Archive

Data, pipeline, and verification code for:

**Theory-guided machine learning for the temperature-growth damage surface: a
specification audit and ground-truth-validated attribution across 133 countries**
Samiuel C. Atuahene, Hilda Amarfio, Ekow Yaleh Quayson, Adwoa Kwegyiriba, Francis Boateng Agyenim

Submitted to *PLOS Climate*.

A specification audit of the temperature-growth damage function across 133 countries
(1962-2022), crossing two exposure measures with three trend structures, a theory-guided
hybrid learner that encodes the same functional form as its econometric anchor, a
500-replicate country-block bootstrap, and a self-specified ground-truth attribution audit
that tests whether a well-fitting model attributes damage to the right driver.

## Independently verified before this was archived

This isn't just "run the scripts and trust the output." Before this repository was
created, the full pipeline was run from scratch in a clean environment containing only
`data/panel_burke2.csv` and `code/` — no pre-existing intermediate files. Every headline
number that came out matched the manuscript exactly: the hybrid's 11.22°C zero crossing
against the 11.04°C econometric anchor, 471 of 500 bootstrap replicates producing a
downward crossing, the [1.7, 18.3]°C 90% interval, Ghana's −3.99 pp/yr damage estimate,
and the exact country rank shifts under the exposure-measure sensitivity check (Pakistan
69 places, Colombia 64, Brazil 60). `code/verify_strict.py` was then run against those
independently regenerated results: **172 of 172 checks passed**, including the 33 checks
that read the submitted manuscript `.docx` directly for parity with the markdown source.

## What's here

### `data/`
- `panel_burke2.csv` — the constructed analysis panel: FAOSTAT Temperature Change (annual
  national temperature anomalies, 1961-2022), Berkeley Earth land temperature
  compilations (1951-1980 climatologies, both country and major-city series), and Our
  World in Data GDP per capita (harmonized World Bank and Maddison Project series)
- `raw/` — the original source files the panel was built from: FAOSTAT's temperature-change
  bulk file and its ISO code lookup, Berkeley Earth's country-level and major-city
  temperature series, and a supplementary global climate-impact compilation

### `code/`
Six sequential scripts reproduce every number and figure in the paper from the raw panel:

```
python3 code/s01_panel_anchor.py        # panel, climatology screen, spec map, anchor
python3 code/s02_cv.py                  # grouped CV with corrected ablation
python3 code/s03_curves.py 500          # damage surface, support, bootstrap, damages
python3 code/s04_audit.py               # self-specified DGP ground-truth SHAP audit
python3 code/s05_figs.py                # figures F01-F13
python3 code/s06_graphical_abstract.py  # graphical abstract
python3 code/verify_strict.py           # 172 checks against manuscript.md AND the .docx
```

Stages 3 and 4 are checkpointed. Pass a second argument to cap wall-clock seconds (e.g.
`python3 code/s03_curves.py 500 200`) and rerun to resume; chunk boundaries do not affect
the output. Working directory must contain `panel_burke2.csv` (copy from `data/`). Total
runtime is about 25 minutes on one core.

Requirements: Python 3.12; numpy, pandas, statsmodels, scikit-learn, lightgbm, xgboost,
shap, matplotlib, python-docx.

Seeds: 42 throughout, except the bootstrap (1000 + b) and the simulation (42 + r).

### `out/`
Every intermediate and final result: the fitted anchor and hybrid model objects
(`anchor.pkl`, `hybrid.pkl`), the damage surface and bootstrap arrays (`curves.npz`,
`boot_ckpt.npz`, `main_curves.npz`), the specification map and cross-validation results
(`spec_table.json`, `cv.json`), the ground-truth audit (`audit.json`,
`audit_reps.csv`, `audit_shap.npz`), the climatology plausibility screen
(`climatology_screen.csv`), country-level damages (`damages2C.csv`), and the
exposure-sensitivity comparison (`exposure_gap.csv`).

## Honesty notes, carried directly from the manuscript

- The paper's founding hypothesis — that correcting exposure measurement would sharpen
  identification — is reported as wrong. Trend controls decide identification; exposure
  weighting does not.
- The growth optimum is not identified (90% bootstrap interval spans [1.7, 18.3]°C). What
  is identified is the sign in hot economies: the marginal effect is negative in 100% of
  replicates at 29°C and above.
- A synthetic ground-truth test shows pure-geography placebos outrank the true temperature
  driver in 100% of pooled-panel replications and 0% after within-transformation, despite
  the pooled model fitting far better out of sample (R² = 0.739 against 0.028) — evidence
  that predictive fit is not evidence of correct attribution.
- A coding error in an earlier draft (the hybrid model's incremental-R² calculation not
  applying the feature-subset ablation consistently) is disclosed and corrected in the
  manuscript text itself, not silently fixed.
- Denmark is excluded from the panel: Berkeley Earth's country-level series for Denmark
  aggregates the Kingdom of Denmark including Greenland, giving a physically implausible
  1951-1980 climatology. Caught by a latitude-based plausibility screen that is now part
  of the method.

## Contact

Dr. Samiuel C. Atuahene — CSIR – Institute of Industrial Research, Accra, Ghana
