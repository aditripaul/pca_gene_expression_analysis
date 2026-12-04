# PCA-Driven Gene-Expression Analysis for Breast Cancer Classification

**A multi-model ablation study on real TCGA-BRCA data (UCSC Xena)**

Author: **Aditri Paul** · Reg. No: 2428010209 · Section C

---

## Overview

This project classifies **Tumor vs. Normal** breast tissue from high-dimensional
gene-expression data. **Principal Component Analysis (PCA)** reduces the feature
space, and four classifiers are compared:

- Logistic Regression
- Linear SVM
- RBF SVM (grid-search tuned)
- PyTorch Multi-Layer Perceptron (MLP)

The project focuses on **false-positive control** (avoiding false cancer diagnoses
under a 9.6:1 class imbalance). An ablation study tests each pipeline stage on its
own: PCA components, variance-based gene filtering, the log1p transformation, and
classifier choice.

> **Disclaimer:** This is an academic research project on open-access,
> de-identified TCGA data. It is **not validated for clinical use**.

---

## Key Results (test set: 243 samples, 220 Tumor and 23 Normal)

| Model | Threshold | FP | FN | Precision | Specificity | Balanced Acc | Macro F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| PCA + Logistic Regression | 0.020 | 4 | 1 | 0.982 | 0.826 | 0.911 | 0.936 | 0.999 |
| PCA + Linear SVM | 0.200 | 5 | 0 | 0.978 | 0.783 | 0.891 | 0.933 | 0.998 |
| PCA + RBF SVM | 0.050 | 7 | 0 | 0.969 | 0.696 | 0.848 | 0.902 | 0.999 |
| **PCA + PyTorch MLP** | **0.795** | **0** | **2** | **1.000** | **1.000** | **0.995** | **0.977** | **0.998** |

**Best model (minimize FP, then maximize balanced accuracy): PCA + PyTorch MLP**

Confusion matrix (MLP):

|  | Pred. Normal | Pred. Tumor |
|---|---|---|
| **True Normal** | 23 | 0 |
| **True Tumor** | 2 | 218 |

**Deployment recommendation:** the MLP scores best on the test set, but
**PCA + Logistic Regression** is the better pick when interpretability, native
probability calibration, deterministic reproducibility, and lightweight deployment
matter (31 parameters vs. 4,130 for the MLP). Choose the MLP when **zero false
positives** is the priority. See the report for the full comparison.

---

## Dataset

Real **TCGA-BRCA** (Breast Invasive Carcinoma) data from the
[UCSC Xena public hub](https://xenabrowser.net/). No login, dbGaP approval, or API
keys required.

| Attribute | Value |
|---|---|
| Total samples | 1,211 (1,097 Tumor / 114 Normal, ~9.6:1 imbalance) |
| Gene features | 20,530 |
| Expression dataset | HiSeqV2 (RSEM-normalized, `log2(x+1)`-transformed) |
| Labels | `sample_type` from the clinical matrix (Primary Tumor / Solid Tissue Normal) |
| Split | 80/20 stratified, 968 train / 243 test |

Direct download URLs (the notebook fetches and caches these automatically):

```text
# Expression (~64 MB)
https://tcga-xena-hub.s3.us-east-1.amazonaws.com/download/TCGA.BRCA.sampleMap%2FHiSeqV2.gz

# Clinical matrix (~1.7 MB)
https://tcga-xena-hub.s3.us-east-1.amazonaws.com/download/TCGA.BRCA.sampleMap/BRCA_clinicalMatrix
```

---

## Methodology

### Preprocessing and feature pipeline

```text
TCGA-BRCA HiSeqV2, log2(RSEM + 1)
  |
  | 1. Log2 reversal: x_norm = 2^x - 1
  v
Normalized expression (1,211 x 20,530)
  | 2. Log1pTransformer: variance stabilization
  | 3. VarianceTopK (k=1000): keep top-variance genes (95.1% reduction)
  | 4. StandardScaler: zero mean, unit variance
  | 5. PCA (30 components): orthogonal features, removes multicollinearity
  v
30-dim features -> LogReg | Linear SVM | RBF SVM | PyTorch MLP
```

All preprocessing steps live inside a scikit-learn `Pipeline` and are **fit on
training data only** (including within each CV fold) to prevent data leakage.

### Models

| Model | Configuration |
|---|---|
| Logistic Regression | L2, `max_iter=5000`, custom class weights |
| Linear SVM | `SVC(kernel="linear", probability=True)`, class weights |
| RBF SVM | `GridSearchCV` (5-fold): `C in {0.1, 1, 10}`, `gamma in {scale, 0.01, 0.001}` |
| PyTorch MLP | `30 -> 64 -> ReLU -> Dropout(0.3) -> 32 -> ReLU -> Dropout(0.3) -> 2`; AdamW (lr=1e-3, wd=1e-4), class-weighted cross-entropy, 40 epochs max, batch 32, early stopping (patience 10, 20% val split) |

### False-positive control

- **Class weighting** with `negative_class_weight_multiplier = 2.0`, which adds an
  extra penalty for misclassifying Normal samples.
- **Decision-threshold optimization on training data only**: maximizes **F0.5**
  (precision-weighted) subject to `precision >= 0.95` and `recall >= 0.80`. If the
  constraints are infeasible, it falls back to balanced-accuracy optimization. The
  chosen threshold is then applied unchanged to the test set.

### Evaluation

5-fold stratified CV (balanced accuracy) on the training set, plus held-out test
metrics: accuracy, balanced accuracy, macro F1, ROC-AUC, precision, specificity,
FP/FN counts, and the optimized threshold.

---

## Ablation Study

Run with 5-fold stratified CV on the **real TCGA-BRCA training data** (968 samples),
varying one factor at a time:

1. **PCA components:** {5, 10, 20, 30, 50, 100, No PCA}
2. **Top-K variance genes:** {100, 200, 500, 1000, 2000, 3000, All genes}
3. **Log1p transformation:** {with, without}
4. **Classifier:** {LogReg, Linear SVM, RBF SVM, MLP}

### Findings

| Finding | Detail |
|---|---|
| **No PCA is competitive** | The no-PCA baseline gets the best CV balanced accuracy (0.998 vs. 0.993 for PCA=30). With a good variance filter, PCA is not strictly needed for this binary task, but it still helps with interpretability, speed, and decorrelated features. |
| **Variance filtering matters most** | TopK=500 reaches 0.997. Using all 20,530 genes drops to 0.969, the worst config. |
| **Log1p helps** | Balanced accuracy goes from 0.973 to 0.993 (+2.0 points). |
| **Classifier choice has a small effect** | RBF SVM is best in CV (0.995), LogReg lowest (0.987). The differences are small. |
| **MLP wins on the test split** | Best test balanced accuracy (0.995) and zero FP, even though its CV score was mid-pack. |

---

## Repository Structure

```text
.
├── ADITRI_PAUL_2428010209_PCA_CANCER_CODE.ipynb   # Full pipeline + ablation study (Colab)
├── ADITRI_PAUL_2428010209_AIML_REPORT.pdf         # Written report (methodology, results, discussion)
├── README.md
└── generated at runtime (Colab working directory / Drive):
    ├── tcga_brca_xena_expr.tsv.gz                 # cached expression data
    ├── tcga_brca_xena_clinical.tsv                # cached clinical matrix
    ├── metrics_summary.csv                        # test-set results, all 4 models
    ├── ablation_study_results.csv                 # full ablation table (mean and std)
    ├── ablation_pca_components.png
    ├── ablation_topk_genes.png
    ├── ablation_log1p.png
    ├── ablation_classifier.png
    └── ablation_heatmap.png
```

The notebook also produces inline figures: the PCA explained-variance curve, a
PC1-vs-PC2 class projection, and the best model's confusion matrix.

---

## Getting Started

### Requirements

- Python 3 (built for **Google Colab**; CPU is enough, GPU optional)
- Packages: `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `torch`

```bash
pip install numpy pandas matplotlib seaborn scikit-learn torch
```

### Running on Google Colab (recommended)

1. Open `ADITRI_PAUL_2428010209_PCA_CANCER_CODE.ipynb` in Colab.
2. Run the cells **top to bottom**:
   - **Cell 0** mounts Google Drive and sets the working directory to
     `/content/drive/MyDrive/workspace/cancer_pca_analysis/`.
   - **Cell 3** downloads the TCGA-BRCA data on first run (~64 MB) and caches it in
     Drive. Later runs load from cache.
   - **Cells 7-8** build, train, and evaluate the four models and write
     `metrics_summary.csv`.
   - **Cell 9** renders the PCA plots and confusion matrix.
   - The **final ablation cell** runs the ablation study and saves the CSV and PNG
     outputs. Run the imports, config, data, transformer, and MLP cells first.
3. Optional: Cell 10 generates a harder synthetic dataset (weak fold-changes, high
   noise) for stress-testing. The published ablation results use the **real**
   training data.

### Troubleshooting

- **HTTP 403 when fetching from the Xena S3 bucket:** if you read the URLs directly
  with `pd.read_csv`, pass `storage_options={"User-Agent": "Mozilla/5.0"}`. The
  notebook avoids this by downloading via `urllib.request.urlretrieve` to Drive first.
- **Missing `sample_type` column:** re-download the clinical matrix. Delete the
  cached `tcga_brca_xena_clinical.tsv` and rerun Cell 3.

---

## Configuration

All experiment settings live in the `CONFIG` dict (Cell 2):

| Key | Default | Purpose |
|---|---|---|
| `test_size` | 0.2 | Stratified hold-out fraction |
| `cv_folds` | 5 | Stratified CV folds |
| `top_k_genes` | 1000 | Variance-filter gene count |
| `n_pca_components` | 30 | PCA dimensionality |
| `use_log1p` | True | Log1p preprocessing toggle |
| `mlp_epochs` / `mlp_hidden` / `mlp_dropout` / `mlp_batch_size` | 40 / (64, 32) / 0.3 / 32 | MLP hyperparameters |
| `optimize_threshold` | True | Train-set threshold optimization |
| `threshold_objective` | `"f0.5"` | Precision-weighted objective |
| `min_precision` / `min_recall` | 0.95 / 0.80 | Threshold constraints |
| `negative_class_weight_multiplier` | 2.0 | Extra penalty on Normal misclassification |
| `random_state` | 42 | Global seed |

**Reproducibility:** seeds are fixed for `random`, `numpy`, and `torch`
(`cudnn.deterministic=True`, `benchmark=False`). MLP training still uses stochastic
mini-batching and dropout, so small run-to-run differences are possible.

---

## Limitations

- Binary Tumor-vs-Normal task only, not molecular subtyping (Luminal A/B, HER2+,
  Basal-like).
- Only **23 Normal test samples** because of the class imbalance, so FP estimates
  are noisy.
- Single TCGA cohort, with no external validation or explicit batch-effect
  correction.
- Pre-normalized (RSEM, log2) source data limits normalization-strategy comparisons.
- The "No PCA" ablation result challenges the PCA-centric framing of the project
  and needs a closer look.

**Future work:** validation on an independent cohort, multi-class subtyping, and a
closer comparison of variance-filter-only vs. PCA pipelines.

---

## References (selected)

1. Golub et al. *Molecular classification of cancer.* Science, 1999.
2. TCGA Research Network. *Comprehensive molecular portraits of human breast tumours.* Nature, 2012.
3. Goldman et al. *Visualizing and exploring cancer genomics data with the UCSC Xena platform.* Nat. Biotechnol., 2020.
4. Jolliffe and Cadima. *Principal component analysis: a review and recent developments.* Phil. Trans. R. Soc. A, 2016.
5. Ringnér. *What is principal component analysis?* Nat. Biotechnol., 2008.

Full bibliography (15 references) in the report PDF.

---

## Acknowledgments

Data provided by **TCGA** via the **UCSC Xena** public hub. Built with scikit-learn,
PyTorch, and the Python scientific stack.
