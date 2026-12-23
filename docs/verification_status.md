# Historical RC1 verification record, with RC2 update below

| Supervisor requirement | Evidence | Status |
|---|---|---|
| Immutable supplementary download or fixed commit | ZIP plus SHA256SUMS; exact locked input file hashes | Prepared, not uploaded to journal; supervisor/editor decision pending |
| README and complete dataset provenance | README, dataset_sources.csv, dataset_specs.json | Prepared |
| Exact historical environment | requirements-original.txt and archived environment logs | Recorded, not recreated locally |
| Source code, configs A–D, reference-only preprocessing, training/inference | Locked notebooks, runnable exports, frozen audit, reference_state.py | Source compiled; state interface equivalence passed on one Wine fold |
| IDs, vocabularies, sample keys, outer/inner and cross-fitting | code/data, archived checkpoints, prepare_splits.py | Primary Wine checked against raw loader; repeated Adult and grouped split IDs reconstructed from archives; no fresh capped raw verification |
| Fair X/D/H/Hdist same sample and splits; audit logs | four replay ZIPs, verify_audit.py, records/verified | Archived replay checked all 12 datasets |
| Predictions, unrounded scores and model parameters | archival X/D/H/Hdist prediction rows, score summaries for other arms, model settings/selections, run_with_params.py | Partial for historical predictions/parameters: not all arms/save formats retained; per-fit parameters emitted on future fresh runs |
| Statistical tests and Table 4–12/Fig. 2–3 reconstruction | rebuild_results.py, check_rebuilt.py, tests/rebuilt | Regeneration and regression checks completed against archival results |
| Fresh small-dataset replication | tests/wine, wine.log, splits_wine.log | Wine 5 outer folds, SVM/kNN/RF only; 53/55 comparable macro-F1 records within 1e-12, 2 differ (max 0.0290381 on unit scale); 2/15 classifier/fold configuration selections differ; XGB missing. Not a full exact reproduction |
| Fresh capped dataset replication | tests/covertype.log, adult.log; archive-only Adult IDs check | Not completed: Covertype HTTP 403 and Adult timed out. Archival replay of capped datasets is not fresh retraining |
| Run summary from predictions | tests/verification_run.log, recomputed_audit/verification.json, check_rebuilt.log | Archived prediction metrics recomputed and verified; tables use archived unrounded scores and verified matched replay metrics |
| Data distribution | Source IDs, original row IDs, score/prediction/checkpoint records; no raw benchmark feature tables | Review applicable provider licenses and journal policy before public distribution |

Archive checks: 60 outer folds, 128,666 held-out assignments, 514,664 inner assignments with zero outer-test overlap; 2,058,656 OOF prediction/label rows; 960 invariance comparisons and 1,920 feature calls; 840 comparable archived metric records, maximum absolute deviation 1.11e-16 on the unit scale. 55 kNN model serialization discrepancies were logged although the compared predictions were identical. No bitwise equality of model files is claimed. The frozen archives are the author's prior full runs, not newly trained models.

The local environment differs from the archived one. The observed Wine differences are not assigned a definitive cause. Results in this package must not be described as an independent complete reproduction of the historical experiment. The reported statistical conclusions remain the authors' archived results; the release candidate retains them unchanged.


# RC2 update — fresh replication completed

The prior RC1 download block and incomplete four-classifier local replay were superseded by the new evidence in fresh_reproduction/. Primary raw sample hashes and regenerated outer/inner partitions match Wine (178), Shuttle (20,000) and Adult (20,000). Wine and Shuttle complete all five fresh outer folds for X/D/H/Hdist and all four classifiers. Wine 78/80 macro-F1 matches, 2,845/2,848 predictions match; all 80 invariance checks pass; Shuttle 80/80 macro-F1 matches, 320,000/320,000 predictions exactly match, 20/20 configuration selections match. Adult completes three folds only (48/48 macro-F1 matches, 192,000/192,000 predictions match). The recorded main library versions match R1; the Python patch version and hardware differ. The supervisor's minimum one small and one capped fresh rerun requirement is met, without claiming perfect Wine reproduction, full 12-dataset independent rerun, or exact system-image reproduction. Code availability still awaits supervisor/editor decision.
