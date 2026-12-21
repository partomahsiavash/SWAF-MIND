> Historical analysis documentation. Public data exclusions and candidate counts are described in [README](../README.md) and [the publication manifest](PUBLICATION_MANIFEST.json). Regenerated outputs are written to `private_run/`.

# SWAF-MIND | Reproducible research code

**Full title:** Uncertainty-Aware Manifold-Constrained Inverse Design of Smart Water–Assisted Foam (SWAF) Brines for Carbonate Wettability Control

SWAF-MIND performs robust **computational inverse screening** of ion-containing brines with a contact-angle surrogate. It is not a validated brine-chemistry/foam-response simulator. The only observed output is contact angle (degrees). The supplied CSV does **not** contain experimental source IDs, generated-vs-real flags, surfactant labels, foam stability or oil recovery. The input file originates from an augmented dataset; therefore, no independent experimental predictive-performance claim is made.

## Run

Python 3.10+ recommended. From project root:

```bash
python -m pip install -r requirements.txt
python run_pipeline.py
```

Run without optional time-intensive figures: `python run_pipeline.py --skip-figures`.
Run without Excel: `python run_pipeline.py --skip-excel`.

All artifacts are saved relative to the project folder. Use `requirements.txt` to reproduce the environment; random seed 42. Each run **overwrites** previous outputs.

## Methods and safeguards

1. Exact duplicate observations removed. Raw row provenance retained as CSV source-row index. Concentration-based group proxy: `floor(NaCl_ppm/1000)`; groups are disjoint among train/validation/calibration/test. **This is not source-study validation** and cannot guarantee independence between generated near-duplicate samples.
2. MinMaxScaler on **training only** for features *and* target. Scaling of held-out samples may exceed [0, 1]; values are intentionally never clipped. Predicted contact angles are inverse-scaled and reported in **degrees**. Normalized error rates use training target range; R² can be negative; normalized errors can exceed 1.
3. Ridge, RandomForest, XGBoost, CatBoost, MLP trained using the same split. Winner selected by validation RMSE; only then evaluated on test. No test-based hyperparameter search.
4. Local adaptive error scale from validation residual kNN; independent calibration-set split conformal score quantiles; test PICP. **Marginal** coverage under exchangeability only, no distribution-free guarantee on shifted, outside-manifold cases.
5. Applicability domain from training PCA reconstruction and nearest-neighbor distance. Validation 95th percentiles establish thresholds.
6. Inverse screening generates only local convex interpolations between neighboring observed *joint* 9-variable input vectors, preserving strong multivariate correlations. It jointly changes operating pressure, temperature and time with brine composition. Top candidates are ranked on predicted angle, interval half-width, operating distance, and a **salt load proxy** (sum of six salt concentration values). Neither cost nor chemical stability nor foam performance is inferred. Pareto candidates are labeled, and optimization ranks are preference-dependent.
7. Interpretation with TreeSHAP (if supported), PCA, target correlations and plot diagnostics are associations **not causal ion effects**.

## Output files

- `results/SWAF_MIND_Numerical_Results.xlsx`: metrics, interval coverage, top computational candidate compositions, audit, partitions, domain summary, limitations.
- `results/SWAF_MIND_All_Predictions.xlsx`: unique observation rows and all five model predictions, 90% interval fields.
- CSV: `model_metrics`, `predictions_all_models`, `best_model_calibrated_predictions`, `conformal_coverage`, `applicability_domain_scores`, `screened_candidate_pool`, `top_30_candidate_designs`; JSON diagnostics and metadata.
- `data/processed`: source-row references, cleaned data, raw split files, all split feature/target scalings.
- `models`: serialized predictors and scalers, conformal reliability model, PCA and kNN support model.
- `figures/SVG`, `figures/JPG`: same figure names and paper-scale captions. JPG: 600 dpi. Preferred serif font: Times New Roman; environment fallback: **Tinos**, metrically compatible. No font files distributed.

## How to interpret the shortlist

A candidate is an untested numerical proposal, interpolated from the supplied data. Candidate performance and confidence **are not prospective experimental validation**. In particular, because salts/temperature/pressure/time are nearly one-dimensional in this CSV, fixed-condition independent optimization of ions is **not identifiable**. The design output represents *screening within this confounded joint operating/composition manifold* rather than confirmed SWAF process optimization.

## Important for publishable evidence

Before submitting a Q1 paper, retrieve the 1,615 unaugmented experimental source rows, study IDs, and SWAF treatment labels. Run source-wise holdout or leave-one-study-out, generate augmented data only within the training partition, obtain genuinely independent chemistry/foam/wettability validation. Report different error metrics on original-scale physical units and calibration results on untouched test observations.

## Primary reference

Partonia S. and Tabatabaei-Nezhad S.A., **A deep learning model for contact angle prediction in carbonate reservoirs under smart water assisted foam injection (SWAF)**, *Scientific Reports* 15, 42264 (2025), DOI 10.1038/s41598-025-26336-y.
