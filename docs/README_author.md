# LCB-FBCRM

This repository contains the Python notebooks for the experimental evaluation of the local, class-balanced fuzzy covering-based representation method (LCB-FBCRM) and its supplementary analyses.

LCB-FBCRM constructs class-support features from training reference objects. A fuzzy covering is learned from training features using anchor prototypes and normalized Gaussian memberships. A threshold-selected max–min relation measures co-membership, while a local distance kernel weights the nearest reference objects. Class-prevalence correction and smoothing produce a normalized class-support vector $Z$. The hybrid representation concatenates the preprocessed features $X$ and the scaled support vector $\lambda Z$.

The notebooks evaluate the contribution of this representation under nested cross-validation. They do not establish independent confirmation of an improvement on previously examined benchmarks.

## Repository contents

| File | Purpose |
| --- | --- |
| [FBCRM_LCB_Nested_Original12_MNIST_TN04.ipynb](FBCRM_LCB_Nested_Original12_MNIST_TN04.ipynb) | Main evaluation: original-feature baseline, LCB-FBCRM and distance-only representations, ablations, noise sensitivity, scalability, and statistical comparisons. |
| [LCB_Supplement_Original12_MNIST_TN04.ipynb](LCB_Supplement_Original12_MNIST_TN04.ipynb) | Supplementary evaluation: matched local/global support, Fuzzy-kNN, GraphDiffusion, purity diagnostics, and duplicate-aware sensitivity analysis. |
| [requirements.txt](requirements.txt) | Core Python package versions for the validation environment. |

Both notebooks are self-contained and load the datasets independently. The supplementary notebook does not require the output of a completed main-notebook run.

## Datasets

The Original12 benchmark contains eleven original datasets and MNIST 784. Raw data are obtained directly from scikit-learn or OpenML.

| Dataset | Raw samples | Raw features | Classes | Source |
| --- | ---: | ---: | ---: | --- |
| Wine | 178 | 13 | 3 | scikit-learn |
| Heart-statlog | 270 | 13 | 2 | [OpenML 53](https://www.openml.org/d/53) |
| Breast Cancer Wisconsin | 569 | 30 | 2 | scikit-learn |
| Vehicle | 846 | 18 | 4 | [OpenML 54](https://www.openml.org/d/54) |
| Segment | 2,310 | 19 | 7 | [OpenML 36](https://www.openml.org/d/36) |
| Page-blocks | 5,473 | 10 | 5 | [OpenML 30](https://www.openml.org/d/30) |
| MAGIC Gamma Telescope | 19,020 | 10 | 2 | [OpenML 1120](https://www.openml.org/d/1120) |
| Adult | 48,842 | 14 | 2 | [OpenML 179](https://www.openml.org/d/179) |
| Bank Marketing | 45,211 | 16 | 2 | [OpenML 1461](https://www.openml.org/d/1461) |
| Shuttle | 58,000 | 9 | 7 | [OpenML 40685](https://www.openml.org/d/40685) |
| Covertype | 581,012 | 54 | 7 | scikit-learn |
| MNIST 784 | 70,000 | 784 | 10 | [OpenML 554, version 1](https://www.openml.org/d/554) |

A reproducible stratified sample of at most 20,000 observations is used for each dataset (seed 42); smaller datasets are retained in full. This protocol evaluates a 20,000-image MNIST subset rather than the official MNIST training/test partition or all 70,000 images. The feature counts refer to the raw inputs, before one-hot encoding and removal of constant features.

Selected datasets from earlier exploratory experiments are not included. Internet access is required on the first run to download uncached datasets.

## Experimental protocol

| Setting | Value |
| --- | --- |
| Outer cross-validation | 5 stratified folds |
| Inner cross-validation | 3 stratified folds |
| Training feature cross-fitting | 3 label-independent folds |
| Random seed | 42 |
| Maximum sample size | 20,000 per dataset |
| Maximum number of anchors | 32 |
| Support smoothing coefficient | 0.05 |
| Classifiers | RBF SVM, kNN, random forest, XGBoost |
| SVM | C = 1; gamma calculated from the corresponding preprocessed training X |
| kNN | k = 5 |
| Random forest and XGBoost | 100 trees |
| Selection metric | Inner-fold macro-F1 |

Fold counts may be reduced when the class or duplicate-group structure prevents the requested split from being feasible. The candidate grid for the local representation and its distance-only comparator is fixed:

| Candidate | Nearest references k | β | Class correction ρ | Fusion weight λ |
| --- | ---: | ---: | ---: | ---: |
| A | 15 | 0.5 | 0.0 | 0.5 |
| B | 50 | 0.5 | 0.5 | 1.0 |
| C | 15 | 0.8 | 0.5 | 1.0 |
| D | 50 | 0.3 | 0.0 | 0.5 |

### Separation of training and evaluation

Numeric imputation, categorical encoding, scaling, anchor fitting, and reference-class support are fitted within the appropriate training or cross-fitting reference partition. Cross-fitted features for a training observation exclude its entire cross-fitting query fold. Outer-test labels are used for stratification and evaluation, not for feature fitting or candidate selection. Inner cross-validation chooses the candidate before outer-test evaluation.

The main notebook compares the selected hybrid representation with the original-feature baseline (`X`), a tuned distance-only comparator (`H_distance`), and additional controls. Its primary comparison is `H_local` versus `X`, using dataset-level macro-F1. The supplementary notebook compares seven arms (`X`, `H_local`, `H_distance`, `H_matched_local`, `H_matched_global`, `H_Fuzzy_kNN`, and `H_GraphDiffusion`). The matched comparison fixes candidate B; Fuzzy-kNN and GraphDiffusion each receive a four-candidate selection budget.

Dataset-level paired analyses use Wilcoxon signed-rank tests and Holm correction. The main notebook additionally reports descriptive Friedman tests. Accuracy, balanced accuracy and macro-F1 are reported; binary ROC-AUC is available in the fold-level records. The supplementary notebook also reports class-level and query-level purity diagnostics, and runs duplicate-aware grouped sensitivity analysis on Segment and Page-blocks.

## Installation

The dependency file pins the core scientific Python packages to the environment used for implementation checks (Python 3.12.16). The checks covered selected folds and functions, not a complete 12-dataset run.

Clone or download the repository, then open a terminal in its root directory.

### Local Jupyter

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux or macOS
source .venv/bin/activate
```

Install the packages and the notebook interface:

```bash
python -m pip install -r requirements.txt
python -m pip install jupyterlab
python -m jupyter lab
```

Open each notebook in a separate kernel and execute its cells from top to bottom.

The package file uses the standard `xgboost` distribution. The implementation checks used the CPU-only distribution `xgboost-cpu==3.4.1`, which exposes the same version of the `xgboost` Python module. On a platform that supports it, the CPU-only distribution can be used instead of the standard one; do not install both in the same environment.

### Google Colab

1. Open the desired notebook in Colab from GitHub or upload the notebook.
2. Upload `requirements.txt` to the session and install the dependencies using `%pip install -r requirements.txt`.
3. Restart the runtime if requested, then run all notebook cells in order.
4. Download the result archive before ending the session.

Both notebooks use local runtime storage by default; they do not mount Google Drive. A CPU runtime is sufficient. The notebooks perform exact reference searches, so execution on the larger datasets, particularly MNIST, can require substantial computation time and memory.

## Outputs and checkpoints

The default local output roots and run directories are:

| Notebook | Output directory (relative to working directory) |
| --- | --- |
| Main | `FBCRM_LCB12_local/lcb12_tn04_iid/` |
| Supplementary | `LCB_supp_original12/supp_original12_tn04/` |

In Colab these roots are located under `/content/`. Set `FBCRM_OUT` and `FBCRM_RUN_ID` before executing the first code cell if a different output location or run identifier is required. Use separate run directories for the two notebooks.

The main notebook accepts `FBCRM_OUTER_MODE=iid` (default) or `grouped` to run a separate duplicate-aware analysis. The supplementary notebook starts with IID cross-validation and executes its prespecified grouped analysis separately.

Key output files include:

| Main evaluation | Supplementary evaluation |
| --- | --- |
| `main.csv`, `inner_scores.csv` | `iid_results.csv`, `baseline_inner_scores.csv` |
| `dataset_means.csv`, `dataset_sd.csv` | `iid_dataset_means.csv`, `iid_dataset_sd.csv` |
| `group_summary.csv`, `paired_tests.csv` | `iid_paired_statistics.csv` |
| `ablation_deltas.csv`, `noise.csv` | `purity_per_query.csv`, `purity_selected_macro.csv` |
| `scalability.csv`, `historical_comparison.csv` | `grouped_results.csv`, `grouped_vs_iid.csv` |

Dataset metadata, sample and split identities, environment details, run configuration, unit checks and completion records are also stored for audit. Partial CSV files are not final results.

Completed evaluation tasks are saved locally as checkpoints. To create a ZIP backup, run:

```python
backup_checkpoints(download=False)
```

In Colab, use `backup_checkpoints(download=True)` to download the ZIP. If a run is interrupted, restore the archived run directory to its original output root and rerun the notebook with the same configuration, run identifier and software environment. Use a new run identifier if the settings or software environment change. Do not mix checkpoints from different releases or different evaluation protocols.

### Historical compatibility

The supplementary notebook includes 660 archived IID records for `X`, `H_local`, and `H_distance` on the eleven original datasets. Reuse requires matching package versions, Python version, configuration, sampled data, and both outer and inner splits. Otherwise the affected evaluation is recomputed; a strict data/split mismatch prevents a historical comparison. No historical MNIST scores are embedded, and its IID evaluations are run afresh.

The archived environment recorded Python 3.13.18 and the following package versions:

| Package | Archived version |
| --- | --- |
| numpy | 2.4.6 |
| pandas | 2.2.3 |
| scipy | 1.16.3 |
| scikit-learn | 1.6.1 |
| xgboost | 3.4.1 |
| psutil | 5.9.5 |
| matplotlib | 3.10.0 |
| threadpoolctl | 3.8.0 |

These historical versions are distinct from the implementation-check environment pinned in `requirements.txt`. Exact archived-result reuse is not expected in the latter environment. The code enforces the historical data/split checks for the eleven original datasets by default; if they fail, inspect the loader, version, and data identity rather than treating an unmatched run as the original experiment. If a new comparison is deliberately conducted with `STRICT_HISTORICAL_MATCH=False`, use a new run ID and report the changed data or split identity.

## Validation status and interpretation

The notebook code has been checked for syntax, reference-only fitting, selected-fold execution, and checkpoint recovery. Actual MNIST loading, sampling and fold generation have been checked; its representations and classifiers were exercised on a smaller verification subset. A complete run on all twelve datasets has not yet been verified. No performance values for unevaluated experiments are supplied.

The reported tests are exploratory because the original benchmark has been used during method development. The optional external validation cell in the supplementary notebook is disabled by default and must be used only with a genuinely unseen dataset under a frozen protocol. Historical timing values and newly measured timings use different measurement contexts and should not be treated as controlled runtime comparisons.

The datasets retain their original source terms. Do not commit private data, credentials, partial result files, checkpoint archives, or local environments to the repository.
