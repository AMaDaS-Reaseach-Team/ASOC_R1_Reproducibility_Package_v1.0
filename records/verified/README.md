# ASOC R1 supplementary audit — verified results
This package consolidates and checks four completed replay backups against the archived R1 scores and frozen partition assignments. It is not a fresh model retraining in the verification environment. Input hashes, run environment, and code hashes appear in verification.json.

## Reproduce verification
Use the original four ZIP backups in `upload/` and the existing ASOC_R1_Supplement_Preparation package unpacked into `supplement_prepared/`. Run:
```
python verified_audit/verify_audit.py --uploads upload --frozen supplement_prepared --out verified_audit
```
The verifier needs Python, NumPy, pandas and SciPy. It checks ZIP integrity, code hashes, complete fold keys, fixed partitions, call logs, recorded invariance tests, OOF identities and predictions, confusion matrices, fold metrics, archived scores and selected configurations, exported CSVs, and recorded mixed-class case weights and supports. Actual model serialization hashes and perturbed prediction arrays were not exported; their comparisons are recorded audit results. The verifier does not regenerate all mixed-neighborhood eligibility counts or recompute the prototype membership relation from the raw feature matrices.

## Interpretations
- Scores are fractions unless explicitly labeled percentage (%) or percentage points (pp).
- X = original features; D = separately inner-tuned Distance-only hybrid; H = LCB-FBCRM; Hdist = distance-only hybrid with the same selected configuration as H. Hdist for RF and XGB is newly evaluated. Compare H with Hdist to assess the matched fuzzy weighting effect.
- `dataset_mean_sd.csv`: sample SD over the five outer folds, not the standard error. `class_recall_pooled.csv`: pooled correct count / pooled class support, plus the unweighted mean and sample SD of fold-level class recall. These differ for rare classes with unequal fold counts.
- `matched_summary.csv`: 12 dataset-level paired mean differences; two-sided signed-rank sign enumeration, zero tolerance 1e-12 on unit scale, rank-biserial effect size, percentile bootstrap CI from 10,000 paired dataset resamples with seed 42 and fixed original dataset order. Holm family includes all FOUR classifiers (not the previous two-classifier family). CI is unadjusted. `leave_one_out.csv` is descriptive sensitivity, not a new confirmatory family.
- `case_selection.csv`: smallest recorded raw row ID per dataset/outcome category across folds among mixed-class neighborhoods. Cases selected by known prediction outcome are diagnostic, not independent evidence of performance. `case_counts.csv` separates all OOF outcomes from recorded mixed-neighborhood eligibility.
- `duplicate_summary_archived.csv`: archived raw exact-duplicate exposure, not a new grouped replay. Grouped evaluations in R1 concern Page-blocks and Segment only; Adult and Magic also have nonzero exact-duplicate exposure.
- Invariance tests compare two pipelines after replacing every held-out outer test label with the next class label while freezing partitions. All feature / score / prediction comparisons passed; 55 serialized model comparisons did not match (all kNN). No assertion of byte-identical fitting or universal absence of leakage should be made.
- The original four ZIPs retain full OOF prediction rows. This compact package includes the verified derived outputs, not an additional copy of the raw OOF data. The other earlier R1 experiments (purity, grouped CV, repeated sampling, noise, computational profiling and additional baselines) are not independently retrained by this replay.
