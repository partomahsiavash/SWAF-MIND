> Historical analysis documentation. Public data exclusions and candidate counts are described in [README](../README.md) and [the publication manifest](PUBLICATION_MANIFEST.json). Regenerated outputs are written to `private_run/`.

# SWAF-MIND | Figure captions and relevance

All figures are generated from the numerical experiment, in `figures/SVG` and `figures/JPG` (600 dpi). Fonts use Times New Roman if available and otherwise Tinos, a serif fallback. The full data source is augmented; none of these figures independently validates a laboratory SWAF formulation.

1. **Fig01_SWAF_MIND_Architecture** – Workflow of the input audit, forward model, adaptive calibrated uncertainty, data-supported candidate screening.
2. **Fig02_Data_Dependency_and_PCA** – Pairwise ion/operating correlations, cumulative PCA explained variance and observed contact angle association with NaCl. These are associations, not isolated physical mechanisms.
3. **Fig03_Observed_vs_Predicted** – Training/validation/test predicted-versus-measured angles, selected model.
4. **Fig04_Benchmark_Model_Comparison** – Validation and untouched test RMSE and normalized MAE of the five benchmarks.
5. **Fig05_Residual_Diagnostics** – Test residual distributions, top model histogram and residual-versus-prediction.
6. **Fig06_Learning_Curves** – RMSE as a function of training fraction for Ridge and validation-selected model.
7. **Fig07_MLP_Loss_Curve** – Internal neural network training MSE in normalized target units.
8. **Fig08_PCA_Embedding** – PCA representation of training and held-out group data; no claim that UMAP is present.
9. **Fig09_Conformal_Uncertainty_and_Calibration** – Coverage-vs-nominal curve, 90% interval fan, and absolute error vs local uncertainty.
10. **Fig10_Applicability_Domain_and_OOD** – PCA reconstruction and nearest-neighbor domain diagnostics, comparative acceptance rate.
11. **Fig11_Inverse_Screening_and_Candidates** – Data-supported shortlist over operating-space mismatch, and selected intervals.
12. **Fig12_Candidate_Brine_Compositions** – Feature-wise normalized ionic profiles of leading computational candidates.
13. **Fig13_Subgroup_Error_Analysis** – Holdout MAE across temperature and NaCl quartiles.
14. **Fig14_SHAP_Global_Importance** – Absolute tree SHAP value summary for a tree benchmark in degree units.
15. **Fig15_SHAP_Beeswarm** – Tree SHAP contribution distribution with correlated-feature caveat.
16. **Fig16_SHAP_Waterfall** – Single validation-sample contribution explanation (not causal).

**Not included:** Attention heatmap (no attention model), classification decision boundary (regression target), calendar heatmap (not calendar data), Sankey/force-directed charts (not a flow network), 3D loss landscape (not essential to the stated engineering question), UMAP (not installed; PCA is sufficient and interpretable for nearly one-dimensional dataset).
