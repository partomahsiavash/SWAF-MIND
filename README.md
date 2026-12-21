<p align="center">
  <img src="assets/swaf-mind-cover.png" alt="SWAF-MIND: smart water-assisted foam, carbonate wetting and manifold-constrained inverse design" width="100%">
</p>

# SWAF-MIND

### Uncertainty-Aware Manifold-Constrained Inverse Design of Smart Water–Assisted Foam Brines for Carbonate Wettability Control

**Predict contact angle. Quantify uncertainty. Screen candidate brines within the support of the available data.**

SWAF-MIND is a Python research framework for studying the relationship between brine composition, operating conditions and carbonate wettability. It compares five regression models, estimates adaptive prediction intervals and ranks computational candidates generated along the observed input manifold.

The repository brings together the research implementation, trained predictors, numerical outputs and 16 figures in both JPG and editable SVG formats. The original and processed source datasets are not distributed.

[Overview](#research-overview) · [Results](#model-performance) · [Uncertainty](#uncertainty-and-applicability) · [Candidate screening](#inverse-screening-results) · [Run the code](#using-the-code) · [Code guide](#code-and-model-guide)

> **Scope of the evidence:** the observed outcome is contact angle, and the supplied dataset has an augmented/mixed origin without row-level experimental provenance. Reported scores describe the archived computational experiment. They do not establish independent experimental generalization, foam stability, oil recovery or field performance.

## Research overview

Conventional forward modelling asks which contact angle is expected for a specified brine and operating point. SWAF-MIND also examines the inverse question: which combinations of composition and operating variables receive favourable predictions while remaining close to the observed data support?

Its screening procedure preserves the strong dependence among the inputs by interpolating between neighbouring joint input vectors. Salt concentrations, pressure, temperature and time move together. Consequently, the output is a set of conditional numerical proposals rather than an independently optimized ion recipe at fixed operating conditions.

| Component | Implementation |
| --- | --- |
| Prediction target | Contact angle, reported in degrees |
| Inputs | Six salt concentrations, pressure, temperature and time |
| Regression benchmarks | Ridge, Random Forest, XGBoost, CatBoost and MLP |
| Model selection | Lowest validation RMSE; test results are not used to select the winner |
| Uncertainty | Locally adaptive split-conformal prediction intervals |
| Data-support assessment | PCA reconstruction error and five-neighbour distance |
| Candidate generation | Local convex interpolation in the joint nine-variable input space |
| Ranking | Predicted angle, uncertainty, operating distance and a salt-load proxy |

![Research workflow: auditing, regression, uncertainty calibration and inverse screening](figures/JPG/Fig01_SWAF_MIND_Architecture.jpg)

*The workflow separates predictive fitting, uncertainty calibration and data-supported screening. The full pipeline can be regenerated locally when an authorized dataset is available.*

## Evaluation design

The archived analysis started with **13,032 rows**. Removing **538 exact duplicates** left **12,494 unique observations**. Rows were grouped using 1,000-ppm NaCl concentration bins, and groups were kept disjoint across the four partitions.

| Partition | Observations | Share of unique rows | Concentration-bin groups | Purpose |
| --- | ---: | ---: | ---: | --- |
| Training | 7,528 | 60.25% | 84 | Fit feature/target scalers and regression models |
| Validation | 2,149 | 17.20% | 22 | Select the predictor; estimate local residual scale and domain thresholds |
| Calibration | 1,054 | 8.44% | 15 | Estimate split-conformal score quantiles |
| Test | 1,763 | 14.11% | 22 | Report held-out errors, interval coverage and domain acceptance |

Both feature and target MinMax scalers are fitted on training data only. Held-out values are allowed to fall outside the training scaling range. Predicted targets are transformed back to degrees before the main error metrics are calculated. The random seed is **42**.

Concentration-bin separation is a useful safeguard against sharing the same bins between partitions. It is **not study-wise validation** and cannot establish independence between augmented samples from unknown experimental sources.

## Model performance

The MLP achieved the lowest validation RMSE and was selected as the forward predictor. The table is ordered by validation RMSE; all values come from the supplied archived outputs.

| Model | Validation RMSE (°) | Test RMSE (°) | Test MAE (°) | Test R² |
| --- | ---: | ---: | ---: | ---: |
| **MLP — selected** | **0.0965** | **0.1330** | **0.0989** | **0.999944** |
| CatBoost | 0.2448 | 0.5231 | 0.4305 | 0.999135 |
| Random Forest | 0.3094 | 0.7126 | 0.5315 | 0.998394 |
| XGBoost | 0.4801 | 1.1101 | 0.8854 | 0.996104 |
| Ridge | 1.0909 | 1.2033 | 0.8531 | 0.995422 |

![Comparison of validation and test errors for the five regression models](figures/JPG/Fig04_Benchmark_Model_Comparison.jpg)

**What the comparison shows.** The MLP has the lowest held-out RMSE and MAE in this experiment. CatBoost is the strongest tree-based benchmark by both test measures. The Random Forest fits the training partition very closely—training RMSE is 0.0028°—but its test RMSE rises to 0.7126°, showing that training fit alone is insufficient for selecting a predictor. XGBoost also shows a substantial increase from validation to test RMSE. Ridge provides a simple linear reference, with higher RMSE than the selected nonlinear model.

The near-unity R² values should be read alongside the dataset structure. The minimum pairwise predictor correlation is approximately **0.9977**, and the first principal component explains **99.9531%** of standardized-by-training-range input variance. This makes the available regression task close to a one-dimensional interpolation problem and limits claims about independent effects of individual ions.

![Selected-model predicted versus observed contact angles across the reported partitions](figures/JPG/Fig03_Observed_vs_Predicted.jpg)

*Agreement with the diagonal describes performance on the available partitions. It does not replace evaluation on independent, unaugmented experiments.*

The complete metric table, including calibration results, median absolute error, signed bias, normalized errors and sMAPE, is available in [model_metrics.csv](results/model_metrics.csv).

## Uncertainty and applicability

### Prediction intervals

SWAF-MIND estimates local error magnitude from validation residuals using nearest neighbours. A separate calibration partition supplies finite-sample conformal score quantiles. The resulting intervals adapt to local residual scale rather than assigning one fixed width to every input.

| Nominal coverage | Empirical test coverage | Mean total interval width (°) |
| --- | ---: | ---: |
| 50% | 51.62% | 0.1915 |
| 70% | 73.00% | 0.2569 |
| 80% | 81.62% | 0.2859 |
| **90%** | **89.22%** | **0.3382** |
| 95% | 92.17% | 0.3942 |

![Prediction-interval coverage, interval examples and local uncertainty diagnostics](figures/JPG/Fig09_Conformal_Uncertainty_and_Calibration.jpg)

At the nominal 90% level, empirical coverage is 0.78 percentage points below nominal. At 95%, the shortfall is larger, at 2.83 percentage points. These are empirical outcomes on 1,763 test rows; they should not be described as exact calibration at every confidence level. Split-conformal guarantees rely on exchangeability and do not provide universal coverage under distribution shift.

### Applicability domain

Prediction accuracy and data support answer different questions. The domain check compares PCA reconstruction error and nearest-neighbour distance with thresholds set at the respective validation 95th percentiles.

| Diagnostic | Archived result |
| --- | ---: |
| Retained PCA dimension | 1 |
| Variance explained by the first component | 99.9531% |
| Test rows accepted by both domain criteria | 53.20% |
| Acceptance of the manifold-based candidate pool | 100% |
| Acceptance of the independently sampled comparison pool | 0% |

![PCA and nearest-neighbour diagnostics for the applicability domain](figures/JPG/Fig10_Applicability_Domain_and_OOD.jpg)

Only about half of the held-out test inputs pass both domain criteria despite the low aggregate prediction error. This supports reporting domain diagnostics alongside point-prediction scores. Candidate acceptance means proximity to the empirical input support; it does not demonstrate chemical stability or physical feasibility.

## Inverse screening results

The original run evaluated **3,999 observed-or-interpolated candidates**. Of these, **1,600** passed the domain and operating-similarity gates, and **421** were nondominated under the four screening objectives. A 30-candidate shortlist applied a NaCl-based diversity preference.

The ranking combines normalized predicted angle, interval half-width, operating distance and total salt-load proxy with weights **0.50, 0.20, 0.20 and 0.10**, respectively. These weights encode preferences; the salt sum is a concentration proxy, not a financial or chemical-feasibility model.

![Inverse-screening trade-offs and predicted intervals for leading candidates](figures/JPG/Fig11_Inverse_Screening_and_Candidates.jpg)

For public distribution, candidate rows matching source input vectors were removed. The released pool contains **2,700 interpolated candidates**, and **17 rows** remain from the original shortlist. Original screening counts, rankings and figures describe the complete historical run; the public subset is not a newly optimized shortlist.

| Public candidate | NaCl (ppm) | Pressure (psi) | Time (h) | Predicted angle (°) | Nominal 90% interval (°) |
| --- | ---: | ---: | ---: | ---: | --- |
| SWAFM-01080 | 33,470.507 | 678.738 | 10.190 | 68.1763 | 68.0685–68.2841 |
| SWAFM-02051 | 37,104.173 | 753.038 | 11.333 | 70.7078 | 70.6000–70.8156 |
| SWAFM-02130 | 37,267.997 | 756.394 | 11.385 | 70.7749 | 70.6671–70.8827 |

These are model predictions, not measured candidate performance. The complete nine-variable compositions and screening fields are in [top_30_candidate_designs.csv](results/top_30_candidate_designs.csv); the historical filename is retained even though its public version contains 17 rows.

<details>
<summary><strong>View composition profiles and additional diagnostics</strong></summary>

![Normalized ionic profiles of candidates from the original screening run](figures/JPG/Fig12_Candidate_Brine_Compositions.jpg)

*Feature-wise normalization supports comparison of profile shapes. It is not a charge-balance, compatibility or foam-stability assessment.*

![SHAP attribution summary for the XGBoost benchmark](figures/JPG/Fig14_SHAP_Global_Importance.jpg)

*The archived SHAP analysis explains the XGBoost benchmark, not the selected MLP. With highly correlated predictors, attribution should not be read as an isolated causal ion effect.*

Additional plots cover residuals, learning curves, the MLP loss curve, PCA embedding, subgroup errors, SHAP beeswarm and a single-sample waterfall. Browse [JPG figures](figures/JPG) or [SVG figures](figures/SVG), and consult the [figure index](docs/FIGURE_INDEX.md).

</details>

## Available files and data policy

| Included | Kept outside the public repository |
| --- | --- |
| Research source code and execution scripts | Original `MS.csv` and all processed source-data splits |
| Five trained regressors, selected predictor, scalers and fitted PCA | Fitted nearest-neighbour support object and reliability calibrator containing source input vectors |
| Aggregate metrics, coverage curves and run metadata | Source-bearing Excel workbooks |
| Prediction-only exports and the released candidate subset | Measured targets, target-revealing residuals, source-row references and concentration-bin IDs in prediction tables |
| Research plots and conceptual cover illustration | Credentials and local environment files |

The source implementation for the withheld fitted objects is included, so authorized users can recreate them locally. Public point prediction remains available through the released MLP and scalers. Original research plots visualize observations as well as predictions. Dataset-file exclusion is not a formal differential-privacy guarantee.

The [publication manifest](docs/PUBLICATION_MANIFEST.json) records the source archive digest, exclusions, transformations and checks. No full model retraining was performed for publication. The archived results should be distinguished from independently reproduced results.

## Using the code

### 1. Install the project

Python **3.11–3.13** is recommended. The stored scikit-learn models use **1.8.0**.

```bash
git clone https://github.com/partomahsiavash/SWAF-MIND.git
cd SWAF-MIND
python -m venv .venv
```

Activate the environment for your platform:

| Platform | Command |
| --- | --- |
| Windows PowerShell | `.venv\Scripts\Activate.ps1` |
| Linux / macOS | `source .venv/bin/activate` |

```bash
python -m pip install -r requirements.txt
```

The public MLP prediction path was checked with NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0 and joblib 1.5.3. Historical XGBoost and CatBoost package versions were not recorded in the source archive, and their serialized-model compatibility was not verified for this release. Load serialized models only from a trusted copy.

### 2. Prepare inputs for point prediction

Provide a local CSV with the exact column names below. A target column is not required for prediction.

| Input group | Required columns | Convention |
| --- | --- | --- |
| Salt concentrations | `NaHCO3_ppm`, `NaCl_ppm`, `CaCl2_ppm`, `MgCl2_ppm`, `KCl_ppm`, `Na2SO4_ppm` | ppm, following the source dataset |
| Pressure | `Pressure_psi` | psi |
| Temperature | `Temperature` | Confirm the original study's unit before preparing new inputs |
| Contact time | `Time_hour` | hours |

```bash
python predict.py --input /path/to/private_inputs.csv --output /path/to/predictions.csv
```

The output contains `prediction_id` and `predicted_angle_deg`. The command validates column presence and finite numerical values, applies the saved training scaler, predicts with the MLP and converts the target back to degrees. It flags inputs outside the training ranges but does not calculate domain acceptance or prediction intervals.

The original training dataset is not needed for this point-prediction command. Keep new input files and their outputs outside tracked project paths when they contain private information.

### 3. Regenerate the full research pipeline

Place an authorized copy of the dataset at `data/original/MS.csv`. It must contain the nine feature columns and the target column `contact_angle`.

```bash
python run_pipeline.py
```

By default, regenerated models, results, figures and processed data go to the ignored `private_run/` directory, preserving the public snapshot.

```bash
python run_pipeline.py --skip-figures --skip-excel
python run_pipeline.py --data /path/to/MS.csv --output-dir /path/to/private_run
```

The full workflow audits rows, creates grouped partitions, trains the five benchmarks, selects the predictor, calibrates intervals, fits the applicability domain, screens candidates and exports results. Excel export uses `openpyxl`. Review custom output locations before committing; the repository's ignore rules cannot protect arbitrary external destinations.

### 4. Check a complete local run

After running the full pipeline with the default dataset and output paths:

```bash
python test_smoke.py
```

This dataset-specific smoke check verifies the archived dataset counts, group separation, scaling, finite predictions, model selection, 16 figures per format and the two regenerated Excel exports. It requires the private dataset and a complete run; it is not a dataset-free installation test.

## Code and model guide

### Where to start

| File or directory | Responsibility | Main entry points or outputs |
| --- | --- | --- |
| `predict.py` | Standalone MLP inference without the research dataset | `predict_frame()`, CSV point predictions |
| `run_pipeline.py` | Orchestrates the full analysis and controls input/output paths | `main()`, `--data`, `--output-dir`, export flags |
| `src/core.py` | Data checks, partitions, regressors, metrics, uncertainty and screening | `read_data()`, `split_data()`, `fit_models()`, `Reliability`, `fit_domain()`, `inverse_screen()` |
| `src/figures.py` | Scientific plots and supported tree-model explanations | JPG/SVG figures and SHAP diagnostics |
| `src/excel_export.py` | Local workbook generation from a complete run | `export_all()`, numerical summary and all-prediction workbooks |
| `models/` | Released learned parameters and preprocessing objects | Predictors, training-fitted scalers and PCA |
| `results/` | Public numerical snapshot | Metrics, coverage, predictions, candidate tables and JSON summaries |
| `docs/` | Scientific background and release traceability | Methods, figure captions and publication manifest |

For point inference, start with `predict.py`. For changing the modelling assumptions, start with `make_models()`, `Reliability` and `inverse_screen()` in `src/core.py`. For reproducing the entire experiment, use `run_pipeline.py` rather than calling stages out of order.

### How the models work in this project

| Model | Mechanism | Configuration used | Role in the reported comparison |
| --- | --- | --- | --- |
| Ridge | Linear regression with L2 coefficient regularization | `alpha=0.25` | Simple linear reference for assessing nonlinear gains |
| Random Forest | Averages predictions from multiple randomized regression trees | 180 trees; minimum leaf size 2; feature fraction 0.85 | Nonlinear ensemble benchmark with a pronounced training–test error gap in this run |
| XGBoost | Adds regularized regression trees sequentially to reduce prediction error | 340 trees; depth 5; learning rate 0.045 | Boosted-tree benchmark and the archived SHAP explanation model |
| CatBoost | Fits a boosted ensemble of symmetric regression trees | 350 iterations; depth 6; learning rate 0.05 | Lowest test error among the tree-based benchmarks in this run |
| MLP | Learns a nonlinear mapping through two fully connected hidden layers | 96 and 48 units; ReLU; Adam; early stopping | Validation-selected predictor used for point prediction, uncertainty and screening |

All five models receive the same training-scaled features and scaled target. The MLP's internal early-stopping validation is a 15% subset of its training input; it is distinct from the external grouped validation partition used for model selection. No attention mechanism or physics simulator is implemented.

The random-forest artifact is stored as `RandomForest.joblib.gz` to reduce file size. `joblib.load()` reads it directly, and its decompressed bytes were checked against the supplied model. The saved best predictor and scalers support point inference; regenerating adaptive intervals or the neighbour-based domain requires the private dataset and the source pipeline.

### Interpretation and reuse

The next scientific validation step is source-wise evaluation on unaugmented experimental records, followed by independent tests of the proposed compositions. Strong input collinearity, unavailable augmentation provenance and the absence of foam or recovery measurements define the present limits of the framework.

**Related publication:** Partonia, S. and Tabatabaei-Nezhad, S. A. (2025). *A deep learning model for contact angle prediction in carbonate reservoirs under smart water assisted foam injection (SWAF).* Scientific Reports, 15, 42264. DOI: 10.1038/s41598-025-26336-y.

No software license was supplied with the source archive, and this repository does not add one. Contact the repository owner regarding reuse permissions. The cover is an AI-generated conceptual illustration; the research figures are the archived computational outputs.
