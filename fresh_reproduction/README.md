# ASOC R1 — fresh nested-CV replication evidence

This addendum supplements the immutable R1 reproducibility package v1.0-rc1. It does not replace any reported score or add any dataset outside Original12. No archived fitted models are used. The archived scores/predictions are used only for comparisons after fitting. No raw benchmark feature table is included.

The fresh runs use Python 3.13.5 and the versions of NumPy, pandas, SciPy, scikit-learn, XGBoost, threadpoolctl, psutil and matplotlib pinned in the original R1 log. The original interpreter was Python 3.13.18; the host CPU, OS/BLAS builds and unrecorded transitive dependencies may differ. Thus this is a fresh matched-library replication, not a bitwise recreation of the original system image.

## Execution

Unpack the parent package and this addendum. From the addendum root, set PARENT to the extracted parent package root. Install the fresh environment (for algorithm execution, IPython is not required). The full observed package list is in requirements-replay.txt; it was assembled using no-dependency wheel installs, so installing the pinned file in a new environment may pull additional transitive dependencies. The original experiment's environment file remains authoritative for the original runs.

```sh
PARENT=/absolute/path/to/ASOC_R1_Reproducibility_Package_v1.0-rc1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python "$PARENT/code/prepare_splits.py" --protocol primary --datasets wine adult shuttle --verify-raw --out new_runs/splits
PYTHONPATH="$PARENT/code" python code/run_with_params_safe.py --datasets wine --out new_runs/wine
python code/compare_wine_audit.py --package "$PARENT" --run new_runs/wine
python code/run_fresh.py --package "$PARENT" --dataset adult --out new_runs/adult --workers 3
python code/run_fresh_shuttle.py --package "$PARENT" --dataset shuttle --out new_runs/shuttle --workers 2
```

The original algorithm code is read from the parent package rather than duplicated or modified. Source checksums are captured in the run environment files. The safe audit wrapper makes only a logging correction: XGBoost's nonfinite missing-value metadata is represented as a string for strict JSON. Model fit, prediction, parameters and scores are not modified. The fresh capped replay driver calls the frozen audit's run_pipeline for each outer fold once, retaining all inner candidate scores, selected configurations, predictions, estimator metadata, feature-call audit and score comparisons. It does not repeat the label-perturbation test from the full archived audit, whereas Wine repeats that entire test. Independent outer folds can be scheduled concurrently without changing their partition, seed or model configuration. CPU time is not compared with timings from the paper.

## Completed Wine result

All five outer folds, four classifiers and four representation arms were freshly fitted under three inner folds and three training cross-fitting folds. The independently repeated held-out-label perturbation passed all 80 checks. Across both original/perturbed trials, 160 feature calls had no reference/query ID overlap or self-match. Against archived audit predictions, 2,845 of 2,848 agree; 78 of 80 fold macro-F1 values match within 1e-12; and 18 of 20 classifier/fold configuration selections match. The two score discrepancies concern kNN/H in folds 2 and 4, with 3 distinct predictions changed across these two folds. Mean macro-F1 for H changes from 0.9716012558 to 0.9772449948 for kNN, while SVM/RF/XGB H means are identical. No original manuscript value is overwritten. The cause of the changed kNN selections is not established.

The file tests/wine_full/comparison_summary.json gives exact counts and numerical discrepancies. The file tests/splits_exact_libs.log verifies primary sample hashes and regenerated folds for Wine and Adult; tests/splits_shuttle.log verifies the same checks for Shuttle.

## Completed capped dataset: Shuttle

Shuttle (OpenML 40685, v1) was independently downloaded, validated and sampled using the original 20,000-row cap. It was selected as the capped completion dataset for computational speed before inspecting its fresh results. All five outer folds were newly trained across SVM, kNN, RF and XGB, X/D/H/Hdist, with the original three inner and three cross-fitting folds and grids. 80/80 macro-F1 values agree with the historical audit within 1e-12 (max absolute difference 1.11e-16). Accuracy and balanced accuracy agree within the same tolerance. All 20 selected configuration pairs match. All 320,000 prediction records (20,000 rows × 4 classifiers × 4 arms) agree exactly. All 80 feature-generation calls have zero query/reference ID overlap and zero self-match. No fresh label-perturbation trial was added for Shuttle; the original archived 12-dataset perturbation audit is retained separately.

## Additional partial capped replay: Adult

Adult (OpenML 179, v1) passed sample/hash/fold verification and completed three of five newly trained outer folds (IDs 0, 1, 2). All 48 available macro-F1, accuracy and balanced-accuracy records match, all 12 configuration pairs match, and all 192,000 available prediction records agree exactly. After the full capped Shuttle replication passed, Adult was stopped deliberately to avoid spending another extended training cycle on a second capped dataset not required by the checklist. The Adult results are partial, not a complete five-fold reproduction. Its checkpoints and comparison summary are retained so the last two folds can be resumed with the exact environment and the same output directory. Mean scores in its partial CSV have a three-fold denominator and must never be used to replace manuscript five-fold means.

## Overall assessment

The supervisor's request for actual retraining on at least one small and one capped benchmark is satisfied (Wine and Shuttle). Wine reproduces most but not all numeric outcomes; Shuttle reproduces all checked outcomes to numerical precision, with identical predictions. This evidence does not establish new performance superiority or independent external validation. It does not imply exact reproduction of all twelve benchmarks. No original manuscript observations have been changed.
