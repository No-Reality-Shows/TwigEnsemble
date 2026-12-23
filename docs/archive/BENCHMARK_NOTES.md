# Local verification results (10 November 2026)

All figures below come from runs in the provided CPU-only sandbox, not a controlled hardware comparison. They are **not** evidence of production fraud-model performance or 10-million-record capability.

- Automated tests: **9/9 passed**, covering exact-threshold logic, classifier class counts, normalized multiclass predictions, regression histograms and updates, deterministic seeded discovery, incremental decay, scikit-learn estimator cloning, model serialization, condition pruning, schema checks, 1-record initial `partial_fit`, and NumPy vs Numba parity.
- Breast-cancer test split (114 completely untouched rows): Twig v2 accuracy 0.9211 initially; **0.9386** after `partial_fit` plus independent temperature calibration. Average precision 0.9943 → 0.9944. Test log loss 0.2411 → 0.1481. RandomForestClassifier on all available fit/update records: accuracy **0.9474**, average precision **0.9950**, log loss **0.1198**.
- Diabetes regression untouched test split (89 rows): Twig v2 R² 0.3788 initially; **0.3959** after `partial_fit` plus condition pruning. RandomForestRegressor on all available fit/update records: R² **0.4396**.
- Rule simplification on the regression example accepted **29 individual condition removals** among the first 40 candidate rules examined; total condition count 425 → 396. This was selected on separate tuning/calibration data, not the test set.
- Synthetic 15,000-row diagnostic: discovery/selection on 10,000 rows accepted 250 rules in approximately **0.85 seconds**. Prediction of 5,000 rows: NumPy ~0.018s, Numba (after JIT warmup) ~0.004s. Benchmarks are too short for robust throughput claims.
- Larger synthetic test: training on **27,000** rows accepted **1,000 rules in ~22.9 seconds**; test accuracy **0.9115** on 8,000 unseen rows; Numba inference on those 8,000 rows took approximately **0.0296 seconds** after warming the kernel. This does not imply linear performance scaling to 10,000 rules or 10 million rows.
- CUDA path: implementation included, **not tested** (no CuPy/CUDA runtime on this host).

The executed `Twig_Ensemble_v2_Experiments.ipynb` contains code, tabular baseline comparisons, diagnostic charts and held-out evaluations so these results can be reproduced or challenged on the target machine.
