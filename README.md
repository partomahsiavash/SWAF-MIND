<p align="center"><img src="assets/swaf-mind-cover.png" alt="SWAF-MIND: smart water-assisted foam and carbonate wetting" width="100%"></p>

# SWAF-MIND

**Uncertainty-Aware Manifold-Constrained Inverse Design of Smart Water–Assisted Foam Brines for Carbonate Wettability Control**

Research code for contact-angle prediction, uncertainty calibration and computational screening of brine compositions in carbonate reservoirs. Five regressors are compared using grouped partitions, with the winner selected on validation RMSE. Local interpolation within the observed input manifold generates candidate compositions and operating conditions.

This repository includes the implementation, trained predictors, numerical results and 16 research figures in SVG and JPG. Original and processed datasets are excluded.

## Reported results

| Model | Validation RMSE (°) | Test RMSE (°) | Test R² |
| --- | ---: | ---: | ---: |
| Ridge | 1.0909 | 1.2033 | 0.995422 |
| Random forest | 0.3094 | 0.7126 | 0.998394 |
| XGBoost | 0.4801 | 1.1101 | 0.996104 |
| CatBoost | 0.2448 | 0.5231 | 0.999135 |
| MLP | **0.0965** | **0.1330** | **0.999944** |

The selected MLP achieved 89.22% empirical coverage for nominal 90% prediction intervals, with a mean width of 0.3382°. These results come from the supplied augmented dataset and concentration-bin partitions. They do not establish independent experimental generalization. Figures and aggregate summaries describe the original run; no retraining was performed for this release.

## Contents

| Path | Contents |
| --- | --- |
| `src/` | Preprocessing, regression, calibration, screening, figures and Excel export |
| `run_pipeline.py` | Full research pipeline; requires the privately supplied dataset |
| `predict.py` | Point predictions from the released MLP without the research dataset |
| `models/` | Five regressors, selected predictor, scalers and fitted PCA |
| `results/` | Aggregate metrics, prediction-only exports and generated candidates |
| `figures/SVG/`, `figures/JPG/` | Original 16 figures in each format |
| `docs/` | Methods, interpretation, figure index and publication manifest |

## Installation

Python 3.11–3.13 is recommended. Stored scikit-learn models use version 1.8.0.

```bash
python -m pip install -r requirements.txt
```

Load serialized models only from a trusted copy. The public MLP prediction path was checked with scikit-learn 1.8.0, NumPy 2.3.5, pandas 2.2.3 and joblib 1.5.3. Historical XGBoost and CatBoost package versions were not recorded in the archive; their deserialization and full retraining were not verified for this release.

## Use the trained predictor

Supply a local CSV with these columns:

```text
NaHCO3_ppm,NaCl_ppm,CaCl2_ppm,MgCl2_ppm,KCl_ppm,Na2SO4_ppm,Pressure_psi,Temperature,Time_hour
```

Temperature follows the original dataset's convention; confirm its unit with the source documentation before using new inputs.

```bash
python predict.py --input /path/to/private_inputs.csv --output /path/to/predictions.csv
```

Output contains sequential identifiers and predicted contact angle in degrees. This command produces point estimates only; it does not evaluate chemical feasibility, applicability-domain acceptance or calibrated uncertainty.

## Reproduce the full analysis

Obtain the dataset through its authorized source and place it locally at `data/original/MS.csv`. It must contain the nine feature columns and `contact_angle`.

```bash
python run_pipeline.py
python test_smoke.py
```

Use `--skip-figures` or `--skip-excel` to omit the corresponding exports. The pipeline writes regenerated models, results and figures to the ignored `private_run/` directory, preserving the public snapshot. The input dataset remains separate. Use `--data` and `--output-dir` for custom locations; review custom output locations before committing. Keep regenerated outputs local and review any future publication separately.

## Data exclusions

Raw data, processed datasets and source-bearing Excel workbooks are withheld. Public prediction tables omit measured targets, revealing residuals, source-row references and concentration-bin identifiers. Source-vector candidates were removed: the public pool contains 2,700 interpolated candidates, and 17 of the original 30 shortlisted candidates remain. Historical counts in the original summaries still refer to the full 3,999-candidate run.

Two fitted objects are withheld: `manifold_NearestNeighbors.joblib` and `reliability_calibrator.joblib`. They retain individual source input vectors, and the calibrator also retains validation residuals. Their implementation is included for local regeneration. The random forest is gzip-compressed as `RandomForest.joblib.gz`; its decompressed bytes match the supplied model and `joblib.load` reads it directly.

Original research plots are retained and visualize observations as well as predictions. This release excludes source dataset files; it is not a formal differential-privacy release. See [the publication manifest](docs/PUBLICATION_MANIFEST.json).

## Scientific scope

The observed target is contact angle. Experimental study identifiers, augmentation provenance, foam stability, oil recovery and independent treatment labels are unavailable. Concentration-bin separation is not study-wise validation. Strong input collinearity limits independent ion-effect interpretation. Rankings are numerical screening proposals, not validated optimal brines or demonstrated field performance. Conformal coverage is marginal under exchangeability and does not guarantee validity under distribution shift.

Details: [methods](docs/METHODOLOGY.md), [results](docs/RESULTS_SUMMARY.md), [figure index](docs/FIGURE_INDEX.md).

## Reference

Partonia, S. and Tabatabaei-Nezhad, S. A. (2025). *A deep learning model for contact angle prediction in carbonate reservoirs under smart water assisted foam injection (SWAF).* Scientific Reports, 15, 42264. DOI: 10.1038/s41598-025-26336-y.

## Licensing

No license was supplied, and this release does not add one. Contact the repository owner regarding reuse permissions. The cover is an AI-generated conceptual illustration and does not depict a measured experiment.
