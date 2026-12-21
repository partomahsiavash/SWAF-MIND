> Historical analysis documentation. Public data exclusions and candidate counts are described in [README](../README.md) and [the publication manifest](PUBLICATION_MANIFEST.json). Regenerated outputs are written to `private_run/`.

# SWAF-MIND | Computed results snapshot

Source input: `MS.csv` (13,032 rows, 9 predictors, 1 outcome); 538 exact duplicate rows removed, leaving 12,494 unique rows. The model was run using grouped NaCl-bin partition (not study-level), train n=7,528, validation n=2,149, calibration n=1,054, test n=1,763. Input features and output scaled with training-only MinMaxScaler; error metrics below in contact-angle degrees.

| Model | Validation RMSE (deg) | Test RMSE (deg) | Test R² |
|---|---:|---:|---:|
| Ridge | 1.0909 | 1.2033 | 0.995422 |
| RandomForest | 0.3094 | 0.7126 | 0.998394 |
| XGBoost | 0.4801 | 1.1101 | 0.996104 |
| CatBoost | 0.2448 | 0.5231 | 0.999135 |
| **MLP** | **0.0965** | **0.1330** | **0.999944** |

MLP selected using validation RMSE; no test-based selection. Adaptive split-conformal interval, nominal 90%: **test empirical coverage 89.22%**, mean total width **0.3382°**. Applicability-domain gate acceptance on held-out test: **53.20%**, reflecting how much stricter domain support can be than predictive fit.

Candidate pool: **3,999** observed/local convex candidates; **1,600** passed the screening gates; **421** nondominated Pareto candidates under four stated objectives; **30** shortlist rows chosen with diversity across NaCl. Ranked top candidate: **68.1763°** predicted contact angle (numerical hypothesis, not a measured physical optimum).

**Do not use these numbers to assert independent experimental performance, causal isolated effects of individual ions, true brine feasibility, foam stability, oil recovery or field-scale SWAF performance.** The input file does not supply raw unaugmented-study IDs or foam outcomes. No laboratory tests were conducted or simulated here.
