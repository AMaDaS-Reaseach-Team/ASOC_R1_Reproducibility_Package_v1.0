# LCB-FBCRM — ASOC R1 reproducibility package
**Release 1.0-rc2 | 23 December 2026 | Original12 only**

This is a fixed, downloadable **review candidate**, not a claim of complete independent reproduction.

**RC2 fresh-reproduction update.** The addendum in `fresh_reproduction/` supersedes the earlier RC1 limitation that a capped fresh run could not be completed. Wine and Shuttle were freshly trained through all five outer folds, four classifiers and X/D/H/Hdist. Wine: 78/80 macro-F1 records match within 1e-12, 2,845/2,848 predictions match, 18/20 selections match; all 80 fresh held-out-label-invariance checks passed. Shuttle: 80/80 score records, 320,000/320,000 predictions, 20/20 selections match; no reference/query ID overlap or self-matches. Adult additionally completed 3/5 folds with exact score/prediction agreement, but is a partial run. The replay environment uses Python 3.13.5 instead of archived Python 3.13.18, with all recorded core scientific library versions matched. The logging-only XGBoost NaN-serialization correction in `code/run_with_params.py` does not change any numerical computation. See `fresh_reproduction/README.md` and its actual logs, predictions, checkpoints and comparison summaries. The original R1 values remain unchanged. The authors' locked notebooks and archived results are preserved. The scope is exclusively Wine, Heart-statlog, Breast Cancer, Vehicle, Segment, Page-blocks, MAGIC, Adult, Bank, Shuttle, Covertype and MNIST. No exploratory datasets are included in the reported analyses. No raw benchmark feature tables are redistributed. Confirm the final distribution route with the supervisor and editor before submission; this package has not been published or shared with a third party.

## 1. Contents and source precedence

- `notebooks/`: byte-identical copies of the seven author-supplied notebooks, with upload suffixes removed. The main/supplementary notebooks cover Original12. Phase 2 Original11 + MNIST is one workload; Original9 + Bank_Covertype + MNIST is an alternative partition, not a separate repetition. The original audit Colab launcher expects the earlier standalone audit archive layout; use the commands below with this package instead.
- `code/main_experiments.py`, `code/supplementary_experiments.py`: executable exports of the locked notebooks; supplementary external-validation cell omitted. The notebook outputs were empty at intake. Full execution of these exports has not been independently verified here.
- `code/frozen_core.py`, `run_audit.py`, `verify_audit.py`, `report_new.py`: frozen implementation and audit tools; replay verifies sample/split identities against archival hashes. `code/reference_state.py` exposes fitted-reference/prediction interfaces without changing the underlying numerical construction; the state adapter was checked on a Wine fold.
- `code/main_original11.py`, `main_mnist.py`, `supp_original11.py`, `supp_mnist.py`: source exports of the historical split workloads. They are retained to trace the origin of the reported archived data; only the 12 retained benchmarks are selected. `phase2_original11.py`, `phase2_mnist.py` export the Phase 2 workloads with optional environment-variable module/dataset selectors. See `docs/source_provenance.json` for export changes.
- `records/phase1/`: curated Original12 unrounded primary, supplementary, matched local/global, noise, purity and grouped results from the previously archived Phase 1 package. `records/phase2/`: archived additional baselines, repeated sampling, sensitivity, profiling and split records; `phase2_checkpoints/` preserves the three exact latest Phase 2 ZIPs. Earlier Phase 2 case examples, legacy timings and old two-classifier component summaries are historical, not replacements for the final audit.
- `records/replay_backups/`: exact four locked audit ZIPs containing all 60 outer folds, prediction/label records for X, D, H and Hdist, selected configurations, and leakage/invariance logs. `records/verified/`: frozen summaries from verified archival replay. The extended four-classifier Hdist comparison and final held-out case summaries use these audit records, not older two-classifier or illustration-only summaries.
- `code/data/`: fixed raw row IDs, outer/inner assignments, class vocabulary, dataset specifications, archived scores and selections. `docs/dataset_sources.csv` and `code/data/dataset_specs.json` give exact loader IDs, recorded versions, OpenML checksums, vocabulary and feature metadata.
- `tests/`: actual verification logs, freshly regenerated numerical tables/figures, local Wine replay and split/interface checks. See `docs/verification_status.md` for what passed and what remains unresolved.
- `docs/locked_inputs.json`: file hashes of all latest author inputs, `SHA256SUMS`: hashes of package files; `docs/README_author.md`, `docs/requirements-author.txt`: original supplied documentation, preserved but not the controlling instructions for archived-score reproduction.

The paper's R1 Section 5 is the controlling interpretation of the reported results. The archived numerical results are not replaced by local test runs. Older notebooks/archives are included for provenance, not separate observations to pool.

## 2. Environment and installation

For original results use **Python 3.13.18** and the recorded package versions in `requirements-original.txt`. The historical full benchmark/audit used that environment; IPython version was not recorded. The supplied author requirements describe a different implementation-check environment (Python 3.12.16). For local archival aggregation and partial replay, `requirements-verified-local.txt` lists the actually observed environment, without XGBoost (not installed locally). Do not equate these environments. Record exact versions and hardware on every new run.

Linux/macOS shell examples, from the extracted package root:

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-original.txt
python --version
python -m pip freeze > environment-resolved.txt
sha256sum -c SHA256SUMS
```

For a numerical archival check only, an available Python 3.12 environment with the local requirements may be used instead. For a fresh four-classifier run, XGBoost must also be installed. Network access is necessary to fetch uncached datasets; do not bypass a failed dataset identity/checksum gate. In Colab, upload/extract this ZIP, change the working directory to its root, verify the installed versions, and invoke the same Python commands using `!python ...` or subprocess. A current Colab runtime is not assumed to match archival versions automatically.

## 3. Dataset and split reconstruction

The seven uncapped datasets retain all rows; five capped datasets are sampled to 20,000 by constrained stratified sampling without replacement (two rows per class reserved, largest-remainder proportional allocation of residual counts). Primary seed 42; repeated sampling seeds 137 and 271 keep quotas fixed. Row IDs refer to the loader's original row order. Sources: scikit-learn loaders (Wine, Breast Cancer, Covertype) and OpenML data IDs 53, 54, 36, 30, 1120, 179, 1461, 40685, 554, recorded version 1; see the exact dataset mapping in the metadata file. Retrieve data from the providers under their applicable terms. The MNIST benchmark is the retained 20,000-row subset, not the official 60k/10k split.

```sh
python code/prepare_splits.py --protocol primary --out generated/splits/primary
python code/prepare_splits.py --protocol repeated --out generated/splits/repeated
python code/prepare_splits.py --protocol grouped --out generated/splits/grouped
# Re-download and check the original sample, class vocabulary, sample hash and split:
python code/prepare_splits.py --protocol primary --datasets wine --verify-raw --out generated/check_wine
python code/prepare_splits.py --protocol repeated --datasets adult --verify-raw --out generated/check_adult
```

The split generator reconstructs class-independent cross-fitting query IDs from archived training row IDs and seeds; reference IDs are their complements. Primary folds: outer StratifiedKFold(5, shuffle=True, random_state=42); inner StratifiedKFold(3, shuffle=True, random_state=142+i); cross-fitting KFold(3, shuffle=True), seeds 1042+10i+j (inner training) and 2042+i (outer training), zero-based indices. Grouped sensitivity on Page-blocks and Segment uses exact raw feature-vector groups (not labels), stratified group outer/inner and GroupKFold for cross-fitting. Primary, repeated and grouped protocols must remain separate.

## 4. Fixed algorithm and parameters

Reference-only numeric imputation/retention/min-max scaling/clipping, categorical missing-level/reference one-hot encoding, constant-column removal. Prototype budget min(32,n), mini-batch k-means random seed 42, n_init=3, max_iter=100, batch size min(1024,max(m,n)). Reference bandwidth is the median of nearest positive inter-prototype distances (>1e-12), lower bound 1e-6, fallback 1; normalized Gaussian memberships and threshold-selected max–min relation. Squared Euclidean distances are clipped at zero and rounded to 12 places, with ties broken by reference row order; block size 128, local bandwidth floor 1e-12, denominator tolerance 1e-30, support smoothing 0.05. Training Z is cross-fitted; its class vocabulary is fixed in the training partition, while counts are reference-specific. Original X uses the full corresponding training preprocessor. Queries use the stored full training reference state; no query labels enter feature construction.

| Candidate | k | beta | rho | lambda |
|---|---:|---:|---:|---:|
| A | 15 | 0.5 | 0 | 0.5 |
| B | 50 | 0.5 | 0.5 | 1 |
| C | 15 | 0.8 | 0.5 | 1 |
| D | 50 | 0.3 | 0 | 0.5 |

Candidates are selected per classifier/outer fold by mean inner macro-F1, ties by listed order. RBF-SVM C=1, cache 256 MB, gamma computed from the original preprocessed training X as 1/(d Var(X)) or 1 if variance is zero, shared across representations in a split. kNN uses min(5,n), uniform weights, Euclidean distance. RF: 100 trees. XGB: 100 trees, depth 6, learning rate 0.3, hist, binary logistic/logloss or multiclass softprob/mlogloss. RF/XGB seed 42, two jobs; unspecified settings follow recorded versions. Distance-only D is separately inner-tuned; Hdist uses H's selected configuration with fuzzy factor removed, no retuning. X, D, H, Hdist share sample and outer/inner assignments. Hnb/Hnc are matched controls on SVM/kNN. Local/global is fixed B, with the kth-neighbor bandwidth retained and only the local restriction removed.

## 5. Execution commands

### Verify archived predictions and reproduce the statistical tables first (offline)

```sh
python code/verify_audit.py --uploads records/replay_backups --frozen code --out generated/verified
python code/rebuild_results.py --audit generated/verified --out generated/tables_figures
python code/check_rebuilt.py --results generated/tables_figures
```

The verifier recomputes accuracy, balanced accuracy and macro-F1 from archived prediction/label arrays of X, D, H and Hdist and checks fold identities, metric agreement and leakage logs. Table reconstruction uses unrounded archived fold scores for primary and other controls (verified against prediction-derived scores where available), and regenerated matched-distance results. It is not independent training. AUC and other supplementary arms use archived scores, because complete score vectors/prediction arrays for every original arm were not saved. The scripts calculate dataset-level paired differences, Friedman tie-corrected average ranks, Wilcoxon exact signed-rank null probabilities (zero tolerance 1e-12), Holm families, signed rank-biserial correlations and unadjusted percentile bootstrap intervals (10,000 paired dataset resamples, seed 42). Tables 4–12 are regenerated as tidy CSV, Figures 2–3 as PDF and plot data (layout is not intended to be byte-identical to the manuscript).

### Fresh primary and matched audit, including fitted estimator metadata

```sh
python code/run_audit.py --smoke --models SVM kNN RF --out runs/synthetic_smoke
python code/run_with_params.py --datasets wine --out runs/wine
python code/run_with_params.py --datasets adult --out runs/adult
python code/run_with_params.py --out runs/original12
python code/report_new.py runs/original12
python code/check_state.py
```

A fresh output directory is mandatory for added per-fit metadata. The wrapper records candidate and full estimator parameters, including SVM gamma, training vocabulary and shape. Archived selection/config settings are supplied, but every original per-fit estimator parameter object was not serialized historically. Fit/predict code and seeds are preserved. Fresh runs require all four classifiers by default; `--models SVM kNN RF` is a clearly marked partial replay. Synthetic smoke runs are not benchmark evidence.

### Main, ablation, locality, purity, duplicate-aware evaluation and noise

```sh
FBCRM_OUT="$PWD/runs/main" FBCRM_RUN_ID=main_original12 python code/main_experiments.py
FBCRM_OUT="$PWD/runs/supp" FBCRM_RUN_ID=supp_original12 python code/supplementary_experiments.py
```

The main export includes main evaluation, component ablation, noise and historical runtime. The supplementary export includes supervised baseline tuning, matched locality B, purity before class correction/smoothing, grouped evaluation, and statistical reporting. Historical data are only reused when the source checks accept the current sample/splits/environment. For final computational timings use Phase 2 profiling, not the earlier main-notebook scalability measurements. For final four-classifier Hdist and held-out audit use the explicit audit runner. For a fresh consolidated run the output files remain under runs/, distinct from records/.

### Phase 2: repeated sampling, sensitivity, four additional SVM hybrids and profiling

```sh
FBCRM_OUT="$PWD/runs/phase2" LCB_MODULES=repeat,sensitivity,baselines,profile,case python code/phase2_original11.py
FBCRM_OUT="$PWD/runs/phase2" LCB_MODULES=repeat,sensitivity,baselines,profile,case python code/phase2_mnist.py
# Optional restricted fresh run (distinct output path):
FBCRM_OUT="$PWD/runs/phase2_adult" LCB_DATASETS=adult LCB_MODULES=repeat,sensitivity,profile LCB_FRESH=1 python code/phase2_original11.py
```

Phase 2 supports checkpointing and scope selection; consult original notebooks for restoring checkpoint ZIPs. Use Original11+MNIST **or** the original nine+Bank/Covertype+MNIST split; do not aggregate both. Sensitivity beta={0.1,0.3,0.5,0.7,0.9}, lambda={0,0.25,0.5,0.75,1}, other parameters fixed at B; these are descriptive, not test-driven selection. Noise uses paired perturbations of scaled numerical test features (sigma=0,0.05,0.10; seed 3042+i), clipping, fixed training and query support recomputation. Additional SVM hybrids use four candidates per method, training-only transformation and scaling.

## 6. Hardware/runtime and verification limitations

Original Phase 2 staged profiles: two logical CPUs and 12.67 GiB RAM; Adult AMD EPYC 7B12 and MNIST Intel Xeon 2.20 GHz. Sizes 2,000/10,000/20,000; fixed B, 80:20 stratified split, sampling/split seed 42, CF seed 2042, three timing repetitions with alternating order. At 20k, median wall time for LCB/D: Adult 18.28/16.54 s; MNIST 85.61/78.26 s. Excludes loading, sampling and nested selection; includes the profiling workflow's fit, prediction and evaluation. RSS is process-wide sampled at 20 ms and boundaries, not incremental memory. Full nested experiments may take substantially longer, especially MNIST; no full-run upper bound is established. The verified local execution used different hardware and versions; see tests/local_environment.json. Exhaustive search remains quadratic for proportionally growing reference/query sizes even though the full relation is not stored.

The archival replay covered all 12 datasets, 60 folds and 2,058,656 prediction rows; 960 label-invariance comparisons and 1,920 feature calls were checked. The initial RC1 local replay used different library versions (Wine three classifiers; XGB unavailable); the fresh RC2 addendum contains updated matched-library four-classifier Wine and Shuttle experiments, along with a partial Adult replay. A bitwise recreation of the original interpreter/hardware environment and fresh retraining of all twelve datasets remain unestablished. No independent numerical replacement of the manuscript results is justified. See the verification status and fresh-reproduction logs before final submission.
