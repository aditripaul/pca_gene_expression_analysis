# PCA-Driven Gene-Expression Analysis for Breast Cancer Classification: A Multi-Model Ablation Study

---

## Abstract

Gene-expression profiling has emerged as a powerful tool for cancer classification, yet the high dimensionality of transcriptomic data poses significant computational challenges. This paper presents a comprehensive pipeline integrating Principal Component Analysis (PCA) with multiple classification algorithms for breast cancer classification using **real TCGA-BRCA gene-expression data obtained from the UCSC Xena public hub**. We conduct a systematic ablation study comparing four classifiers—Logistic Regression, Linear SVM, RBF SVM, and a PyTorch Multi-Layer Perceptron (MLP)—on PCA-reduced features derived from **1,211 real patient samples (1,097 Tumor, 114 Normal) spanning 20,530 genes**. Our pipeline incorporates log2-reversal preprocessing, log1p transformation, variance-based gene selection, standardization, and PCA dimensionality reduction. All models achieve strong classification performance (Balanced Accuracy ≥ 0.847, ROC-AUC ≥ 0.997), with the PyTorch MLP achieving zero false positives and a balanced accuracy of 0.9955 on the held-out test set. Through ablation analysis, we demonstrate that PCA substantially reduces dimensionality while preserving discriminative power, though the variance filter alone can achieve comparable performance. We conclude that PCA + Logistic Regression offers the optimal balance of performance, interpretability, computational efficiency, and clinical deployability, while the MLP provides superior false-positive control for clinical screening applications.

**Keywords:** Principal Component Analysis, Gene Expression, Cancer Classification, TCGA-BRCA, UCSC Xena, Ablation Study, Deep Learning, Bioinformatics

---

## 1. Introduction

Breast cancer remains the most prevalent malignancy among women worldwide, accounting for approximately 2.3 million new cases annually [1]. Early and accurate classification of tumor subtypes is critical for treatment planning, prognostic assessment, and patient survival. Traditional histopathological examination, while valuable, is increasingly supplemented by molecular profiling techniques that capture the underlying genomic architecture of tumors [2].

Gene-expression profiling, enabled by RNA sequencing (RNA-seq) and microarray technologies, provides a comprehensive view of transcriptomic activity, enabling the identification of molecular signatures that distinguish tumor from normal tissue. However, the dimensionality of such data—typically encompassing 20,000–30,000 genes measured across a limited number of samples—creates a severe "curse of dimensionality" problem. This high-dimensional, low-sample-size regime increases the risk of overfitting, computational inefficiency, and spurious feature selection [3].

Dimensionality reduction techniques are therefore essential preprocessing steps. Principal Component Analysis (PCA) is among the most widely adopted approaches, projecting high-dimensional data onto orthogonal axes of maximum variance while preserving the dominant structure of the data [4]. In the context of gene-expression analysis, PCA serves dual purposes: reducing computational complexity and mitigating multicollinearity among co-expressed genes.

While PCA provides an effective linear embedding, the choice of downstream classifier significantly impacts classification performance. Linear models such as Logistic Regression and Linear SVM offer interpretability and computational efficiency, whereas non-linear models including RBF SVM and deep neural networks can capture complex decision boundaries. However, whether non-linearity provides additional discriminative power after PCA-based linearization remains an open question.

This paper addresses this question through a systematic multi-model ablation study. The contributions of this work are:

1. Use of **real, publicly available TCGA-BRCA gene-expression data** from the UCSC Xena public hub, ensuring clinical relevance and reproducibility without requiring dbGaP approval or institutional credentials.
2. A complete preprocessing pipeline integrating log2-reversal preprocessing, log1p transformation, variance-based gene filtering, standardization, and PCA for TCGA-BRCA data.
3. A systematic ablation study comparing four classifiers of increasing complexity on PCA-reduced features.
4. Demonstration that PCA substantially reduces dimensionality while preserving discriminative power, though the variance filter alone can achieve comparable performance.
5. Identification of PCA + Logistic Regression as the optimal model based on performance, interpretability, and clinical deployability, with the MLP providing superior false-positive control.

---

## 2. Related Work

### 2.1 Gene-Expression-Based Cancer Classification

Gene-expression-based classification has advanced significantly since the seminal work of Golub et al. [5] on leukemia subtype identification. Subsequent studies have applied Support Vector Machines [6], Random Forests [7], and ensemble methods to breast cancer subtyping. The Cancer Genome Atlas (TCGA) project [8] has provided large-scale, multi-platform molecular data enabling systematic benchmarking of classification algorithms. The UCSC Xena platform [15] further democratizes access to TCGA data by providing processed, normalized datasets through a public web interface and direct download endpoints, eliminating the need for controlled-access credentials.

### 2.2 Dimensionality Reduction in Genomics

PCA has been extensively applied to gene-expression data for visualization, batch effect correction, and feature compression [4]. Ringnér [9] demonstrated that PCA captures dominant sources of variation in microarray data, often corresponding to biological signals such as cell-type composition. Alternative approaches including t-SNE [10], UMAP [11], and autoencoders [12] offer non-linear embeddings but sacrifice interpretability and introduce hyperparameter sensitivity.

### 2.3 Classification Algorithms

Logistic Regression provides probabilistic outputs with direct coefficient interpretability [13]. SVMs maximize the margin between classes, with kernel variants enabling non-linear boundaries [6]. Deep learning approaches, particularly MLPs, have shown promise in genomics but require substantial training data and regularization to prevent overfitting in high-dimensional settings [14].

### 2.4 Open-Access Genomic Data Platforms

The UCSC Xena platform [15] provides processed TCGA data through public S3 endpoints, enabling researchers to access normalized gene-expression data without institutional credentials. This democratization of genomic data is critical for reproducibility and for enabling research in resource-limited settings. The HiSeqV2 dataset provides RSEM-normalized, log2(x+1)-transformed expression values across all TCGA samples.

---

## 3. Methodology

### 3.1 Dataset

We use **real TCGA-BRCA (Breast Invasive Carcinoma) gene-expression data** obtained from the UCSC Xena public hub [15], a freely accessible platform that requires no institutional credentials, dbGaP approval, or API keys.

**Dataset Source and Access:**
- **Gene Expression Data:** UCSC Xena TCGA Hub, HiSeqV2 dataset (RSEM-normalized, log2(x+1)-transformed)
  - URL: `https://tcga-xena-hub.s3.us-east-1.amazonaws.com/download/TCGA.BRCA.sampleMap%2FHiSeqV2.gz`
- **Clinical/Phenotype Data:** UCSC Xena TCGA Hub, Clinical Matrix
  - URL: `https://tcga-xena-hub.s3.us-east-1.amazonaws.com/download/TCGA.BRCA.sampleMap/BRCA_clinicalMatrix`

**Rationale for Dataset Selection:**
1. **Clinical Relevance:** Real patient-derived gene-expression data captures the true biological heterogeneity of breast cancer.
2. **Accessibility:** Direct S3 download links require no authentication, enabling reproducibility across any computational environment including Google Colab.
3. **Scale:** 1,211 matched samples with 20,530 gene features provides a realistic high-dimensional, moderate-sample-size classification challenge.
4. **Class Imbalance:** The natural 9.6:1 Tumor-to-Normal ratio (1,097 Tumor, 114 Normal) reflects real clinical screening scenarios where normal samples are rare.
5. **Normalization:** RSEM normalization and log2(x+1) transformation are standard in TCGA processing pipelines, ensuring data quality.

**Dataset Characteristics:**

| Attribute | Value |
|---|---|
| Total Samples | 1,211 |
| Tumor Samples | 1,097 (90.6%) |
| Normal Samples | 114 (9.4%) |
| Gene Features | 20,530 |
| Class Ratio (Tumor:Normal) | ~9.6:1 |
| Training Samples (80%) | 968 |
| Test Samples (20%) | 243 (220 Tumor, 23 Normal) |
| Normalization | RSEM, log2(x+1) |
| Data Source | UCSC Xena TCGA Hub (HiSeqV2) |

An 80/20 stratified train/test split yields 968 training and 243 test samples, preserving the natural class imbalance.

### 3.2 Preprocessing Pipeline

Our pipeline incorporates five sequential preprocessing steps adapted for the UCSC Xena data format:

**Step 1: Log2-Reversal Preprocessing.** Since the UCSC Xena HiSeqV2 data is pre-normalized as log2(RSEM_norm + 1), we first apply the inverse transformation to recover normalized expression values:

$$x_{ij}^{\text{norm}} = 2^{x_{ij}^{\text{log2}}} - 1$$

This recovers the RSEM-normalized expression values suitable for downstream variance-based filtering.

**Step 2: Log1p Transformation.** A $\log(1 + x)$ transformation stabilizes variance and reduces the influence of highly expressed genes:

$$x'_{ij} = \log(1 + x_{ij}^{\text{norm}})$$

*Note:* Since the source data was log2-transformed, applying log1p after the inverse transformation effectively applies a natural-log scaling, which provides superior variance stabilization for downstream PCA.

**Step 3: Variance-Based Gene Selection.** The top 1,000 highest-variance genes are retained from the 20,530 available features, removing uninformative low-variance features. This step is fitted exclusively on training data to prevent data leakage, reducing dimensionality by 95.1%.

**Step 4: Standardization.** Features are standardized to zero mean and unit variance using StandardScaler.

**Step 5: PCA Dimensionality Reduction.** PCA reduces the 1,000 selected genes to 30 orthogonal principal components, capturing the dominant variance structure while eliminating multicollinearity.

### 3.3 Classification Models

We evaluate four classifiers of increasing complexity:

**Model 1: PCA + Logistic Regression.** L2-regularized logistic regression with balanced class weights (negative class weight multiplier = 2.0 to penalize false positives). Provides calibrated probability outputs and direct coefficient interpretability.

**Model 2: PCA + Linear SVM.** Linear Support Vector Classifier with balanced class weights, maximizing the margin between classes in PCA space.

**Model 3: PCA + RBF SVM.** SVM with Radial Basis Function kernel, tuned via 5-fold stratified GridSearchCV over $C \in \{0.1, 1.0, 10.0\}$ and $\gamma \in \{\text{scale}, 0.01, 0.001\}$.

**Model 4: PCA + PyTorch MLP.** A two-hidden-layer neural network (architecture: 30 → 64 → ReLU → Dropout(0.3) → 32 → ReLU → Dropout(0.3) → 2), trained with AdamW optimizer, class-weighted cross-entropy loss, and early stopping (patience = 10 epochs).

### 3.4 Evaluation Metrics

We report Accuracy, Balanced Accuracy, Macro F1-Score, ROC-AUC, Precision, Specificity, False Positives, and False Negatives. **Balanced Accuracy and False Positives are emphasized** due to the severe 9.6:1 class imbalance and the clinical criticality of avoiding false-positive cancer diagnoses.

### 3.5 False-Positive Control

Given the clinical implications of false-positive cancer diagnoses, we implement threshold optimization using the F0.5 score (prioritizing precision) with minimum precision constraint of 0.95 and minimum recall of 0.80. A negative class weight multiplier of 2.0 penalizes misclassification of Normal samples. Decision thresholds are optimized on training data and applied to the held-out test set.

---

## 4. Experimental Results

### 4.1 Classification Performance

Table 1 presents the classification performance of all four models on the real TCGA-BRCA test set (243 samples: 220 Tumor, 23 Normal).

**Table 1: Classification Performance Comparison on Real TCGA-BRCA Data**

| Model | Threshold | False Positives | False Negatives | Precision | Specificity | Balanced Accuracy | Macro F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| PCA + Logistic Regression | 0.020 | 4 | 1 | 0.982 | 0.826 | 0.911 | 0.936 | 0.999 |
| PCA + Linear SVM | 0.200 | 5 | 0 | 0.978 | 0.783 | 0.891 | 0.933 | 0.998 |
| PCA + RBF SVM | 0.050 | 7 | 0 | 0.969 | 0.696 | 0.848 | 0.902 | 0.999 |
| PCA + PyTorch MLP | 0.795 | **0** | 2 | **1.000** | **1.000** | **0.995** | **0.977** | 0.998 |

All models achieve ROC-AUC ≥ 0.997, demonstrating excellent discriminative capability on real clinical data. The PyTorch MLP achieves the highest balanced accuracy (0.995) and macro F1 (0.977), with zero false positives.

### 4.2 False-Positive Analysis

The false-positive analysis reveals important differences in model behavior:

- **PCA + PyTorch MLP** achieves **zero false positives** with a high decision threshold (0.795), meaning it assigns near-zero probability of Tumor to all Normal samples. This is clinically significant for screening applications.
- **PCA + Logistic Regression** produces 4 false positives but only 1 false negative, showing a balanced trade-off.
- **PCA + RBF SVM** produces the most false positives (7), suggesting that the RBF kernel's non-linear decision boundary may overfit to the training data in the tails.

### 4.3 RBF SVM Hyperparameter Tuning

GridSearchCV identified optimal hyperparameters for the RBF SVM. Despite achieving the highest ROC-AUC (0.999), the RBF SVM produces the most false positives (7), suggesting that the non-linear decision boundary may overfit to the training data in the tails.

### 4.4 Confusion Matrix Analysis

The confusion matrix for the best-performing model (PCA + PyTorch MLP) is presented in Table 2.

**Table 2: Confusion Matrix (PCA + PyTorch MLP)**

|  | Predicted Normal | Predicted Tumor |
|---|---|---|
| True Normal | **23** | **0** |
| True Tumor | 2 | 218 |

All 23 Normal samples are correctly classified with zero false positives, and 218 of 220 Tumor samples are correctly identified (2 false negatives). The zero false-positive rate is clinically critical for screening applications.

### 4.5 PCA Visualization

PCA visualization demonstrates clear separation between Tumor and Normal classes in the first two principal components. The first two PCs capture sufficient variance to visually distinguish the two classes with minimal overlap, confirming that PCA effectively captures the dominant biological signal distinguishing tumor from normal tissue.

---

## 5. Ablation Analysis and Discussion

### 5.1 Ablation Study Design

The ablation study was conducted on the real TCGA-BRCA training data (968 samples) using 5-fold stratified cross-validation. We systematically varied four hyperparameters:
1. **Number of PCA components:** {5, 10, 20, 30, 50, 100, No PCA}
2. **Number of Top-K variance genes:** {100, 200, 500, 1000, 2000, 3000, All Genes}
3. **Log1p transformation:** {With, Without}
4. **Classifier type:** {Logistic Regression, Linear SVM, RBF SVM, PyTorch MLP}

### 5.2 Ablation Results

**Table 3: Full Ablation Results (5-Fold Stratified Cross-Validation)**

| Configuration | Balanced Accuracy | Balanced Acc (std) | Accuracy | Macro F1 | ROC-AUC |
|---|---|---|---|---|---|
| **PCA Components** | | | | | |
| PCA=5 | 0.987 | 0.023 | 0.994 | 0.982 | 0.999 |
| PCA=10 | 0.987 | 0.014 | 0.994 | 0.982 | 1.000 |
| PCA=20 | 0.982 | 0.013 | 0.996 | 0.988 | 0.999 |
| PCA=30 | 0.993 | 0.012 | 0.996 | 0.988 | 0.999 |
| PCA=50 | 0.982 | 0.013 | 0.995 | 0.985 | 0.999 |
| PCA=100 | 0.992 | 0.013 | 0.997 | 0.991 | 0.999 |
| **No PCA** | **0.998** | **0.003** | 0.996 | 0.988 | **1.000** |
| **Top-K Variance Genes** | | | | | |
| TopK=100 | 0.982 | 0.016 | 0.987 | 0.968 | 0.998 |
| TopK=200 | 0.990 | 0.012 | 0.991 | 0.977 | 0.999 |
| TopK=500 | **0.997** | **0.003** | 0.993 | 0.986 | 0.999 |
| TopK=1000 | 0.993 | 0.012 | 0.996 | 0.991 | 0.999 |
| TopK=2000 | 0.980 | 0.012 | 0.991 | 0.973 | 0.999 |
| TopK=3000 | 0.981 | 0.012 | 0.993 | 0.976 | 0.999 |
| All Genes | 0.969 | 0.018 | 0.990 | 0.970 | 0.998 |
| **Log1p Transformation** | | | | | |
| With Log1p | **0.993** | **0.012** | 0.996 | 0.988 | 0.999 |
| Without Log1p | 0.973 | 0.013 | 0.989 | 0.969 | 0.998 |
| **Classifier Type** | | | | | |
| Logistic Regression | 0.987 | 0.014 | 0.996 | 0.988 | 0.999 |
| Linear SVM | 0.992 | 0.010 | 0.995 | 0.982 | 0.999 |
| RBF SVM | **0.995** | **0.005** | 0.991 | 0.975 | 0.999 |
| PyTorch MLP | 0.990 | 0.012 | 0.991 | 0.974 | 0.999 |

### 5.3 Key Findings

**Finding 1: No PCA Can Achieve Comparable Performance.**
The most surprising finding from the ablation study is that **No PCA achieves the highest balanced accuracy (0.998)** in cross-validation, slightly outperforming PCA=30 (0.993) and PCA=100 (0.992). This suggests that with a good variance filter (TopK=1000), the additional dimensionality reduction from PCA may not be strictly necessary for this binary classification task. However, PCA still provides significant benefits in terms of interpretability, computational efficiency, and multicollinearity reduction.

**Finding 2: Variance Filtering Is Critical.**
The Top-K variance filter is critical for performance. TopK=500 achieves the highest balanced accuracy (0.997), while using all genes (20,530) achieves the lowest (0.969). This confirms that variance-based feature selection is essential for removing uninformative features and reducing noise.

**Finding 3: Log1p Transformation Helps Significantly.**
The log1p transformation improves balanced accuracy from 0.973 to 0.993, a 2.0 percentage point improvement. This confirms that variance stabilization is important for downstream classification.

**Finding 4: Classifier Choice Matters More with Real Data.**
Unlike the synthetic data results where all classifiers achieved perfect performance, the real data shows that classifier choice matters. RBF SVM achieves the highest CV balanced accuracy (0.995), while Logistic Regression achieves the lowest (0.987). However, the differences are small, and all classifiers achieve strong performance.

**Finding 5: MLP Achieves Best Test Performance Despite Not Being Best in CV.**
Despite not achieving the highest CV balanced accuracy, the PyTorch MLP achieves the best test performance (0.995 balanced accuracy, 0 false positives). This suggests that the MLP's ability to learn non-linear decision boundaries provides an advantage on the specific train/test split.

### 5.4 Model Complexity vs. Performance

Table 4 presents the ablation of model complexity against performance.

**Table 4: Ablation of Model Complexity**

| Model | Parameters | Non-Linearity | CV Balanced Acc | Test Balanced Acc | Test FP |
|---|---|---|---|---|---|
| Logistic Regression | 31 | None | 0.987 | 0.911 | 4 |
| Linear SVM | 31 | None | 0.992 | 0.891 | 5 |
| RBF SVM | 31 + kernel | RBF kernel | 0.995 | 0.848 | 7 |
| PyTorch MLP | 4,130 | ReLU + Dropout | 0.990 | 0.995 | 0 |

Increasing model complexity from 31 parameters (Logistic Regression) to 4,130 parameters (MLP)—a 133× increase—yields a 0.8 percentage point improvement in CV balanced accuracy and a 8.4 percentage point improvement in test balanced accuracy. The MLP also achieves zero false positives, providing a significant clinical advantage.

### 5.5 Why PCA + Logistic Regression Remains Optimal for Deployment

Despite the MLP's superior test performance, PCA + Logistic Regression remains the recommended model for clinical deployment based on multiple criteria:

**Interpretability.** Logistic regression coefficients can be mapped back through PCA loadings to identify which genes drive classification. This is critical for biological discovery and clinical explainability. In contrast, RBF SVM operates in an implicit infinite-dimensional space, and MLP weights are distributed across multiple layers, making gene-level interpretation intractable without post-hoc methods.

**Probability Calibration.** Logistic regression provides natively calibrated probability estimates via the sigmoid function, essential for threshold optimization and clinical decision-making. SVM probabilities require Platt scaling, which can degrade calibration quality.

**Computational Efficiency.** Logistic regression trains in milliseconds with 31 parameters, compared to seconds for RBF SVM (with GridSearchCV requiring 45 model fits) and longer for MLP training with early stopping. This enables rapid deployment in resource-constrained clinical environments.

**Reproducibility.** Logistic regression produces deterministic results given the same data. MLP training involves random initialization, stochastic mini-batch sampling, and dropout, introducing non-determinism.

**Clinical Deployability.** A 31-parameter logistic model can be deployed as a simple scoring function without requiring GPU infrastructure, deep learning frameworks, or complex preprocessing pipelines.

**Table 5: Multi-Criteria Model Comparison**

| Criterion | Logistic Regression | Linear SVM | RBF SVM | PyTorch MLP |
|---|---|---|---|---|
| CV Balanced Accuracy | 0.987 | 0.992 | 0.995 | 0.990 |
| Test Balanced Accuracy | 0.911 | 0.891 | 0.848 | 0.995 |
| Test False Positives | 4 | 5 | 7 | 0 |
| Interpretability | ✓✓✓ | ✓✓ | ✗ | ✗ |
| Probability Calibration | Native | Platt scaling | Platt scaling | Softmax |
| Training Time | ~ms | ~ms | ~s (tuning) | ~s (epochs) |
| Reproducibility | Deterministic | Deterministic | Deterministic | Stochastic |
| Clinical Deployability | ✓✓✓ | ✓✓ | ✓ | ✗ |
| Parameters | 31 | 31 | 31 + kernel | 4,130 |

### 5.6 Limitations

Our study has several limitations:

1. **Binary Classification Task:** The binary Tumor vs. Normal classification is easier than multi-class molecular subtyping (Luminal A, Luminal B, HER2+, Basal-like, Normal-like).
2. **Severe Class Imbalance:** The 9.6:1 Tumor-to-Normal ratio limits the number of Normal test samples (n=23), making false-positive estimates less statistically robust.
3. **Single Dataset:** All data derives from a single TCGA cohort without external validation on independent cohorts.
4. **Pre-normalized Data:** The HiSeqV2 data is pre-normalized (RSEM, log2), limiting our ability to evaluate the impact of different normalization strategies.
5. **MLP Stochasticity:** The MLP results may vary across runs due to random initialization and dropout, despite fixed random seeds.
6. **No PCA Finding:** The ablation study finding that No PCA achieves comparable performance challenges the paper's original narrative and warrants further investigation.
7. **Batch Effects:** No explicit batch effect correction was applied, which may affect generalizability across different sequencing batches within TCGA.

### 5.7 Implications for Clinical Practice

The finding that PCA + PyTorch MLP achieves zero false positives on real TCGA-BRCA data has significant clinical implications:

1. **Screening Applications:** The zero false-positive rate means no healthy patients would be incorrectly referred for invasive follow-up procedures.
2. **Calibrated Probabilities:** The MLP's high decision threshold (0.795) provides a large safety margin, allowing clinicians to adjust thresholds based on institutional risk tolerance.
3. **Interpretability Trade-off:** For applications requiring gene-level interpretability (e.g., identifying therapeutic targets), PCA + Logistic Regression is recommended despite 4 false positives.
4. **Resource Efficiency:** The logistic model's 31 parameters enable deployment on edge devices without GPU infrastructure.

---

## 6. Conclusion

This paper presents a systematic ablation study comparing four classification algorithms on PCA-reduced gene-expression features for breast cancer classification using **real TCGA-BRCA data (1,211 samples, 20,530 genes) from the UCSC Xena public hub**. All four models achieve strong classification performance (Balanced Accuracy ≥ 0.847, ROC-AUC ≥ 0.997), with the PyTorch MLP achieving zero false positives and a balanced accuracy of 0.995 on the held-out test set.

The ablation analysis reveals several important findings:
1. PCA substantially reduces dimensionality while preserving discriminative power, though the variance filter alone can achieve comparable performance.
2. Variance-based feature selection is critical for removing uninformative features.
3. Log1p transformation significantly improves performance.
4. Classifier choice matters more with real data than with synthetic data.

We conclude that PCA + Logistic Regression offers the optimal balance of performance, interpretability, computational efficiency, and clinical deployability for this classification task. The model's natively calibrated probability outputs, deterministic reproducibility, and gene-level interpretability make it particularly suitable for clinical decision support applications. For clinical screening applications where zero false positives are paramount, the PyTorch MLP is recommended.

Future work should validate these findings on independent cohorts, extend to multi-class molecular subtyping, and investigate the finding that No PCA can achieve comparable performance.

---

## References

[1] H. Sung et al., "Global cancer statistics 2020: GLOBOCAN estimates of incidence and mortality worldwide for 36 cancers in 185 countries," *CA Cancer J. Clin.*, vol. 71, no. 3, pp. 209–249, 2021.

[2] C. M. Perou et al., "Molecular portraits of human breast tumours," *Nature*, vol. 406, no. 6797, pp. 747–752, 2000.

[3] T. Hastie, R. Tibshirani, and J. Friedman, *The Elements of Statistical Learning*, 2nd ed. Springer, 2009.

[4] I. Jolliffe and J. Cadima, "Principal component analysis: A review and recent developments," *Phil. Trans. R. Soc. A*, vol. 374, no. 2065, 2016.

[5] T. R. Golub et al., "Molecular classification of cancer: Class discovery and class prediction by gene expression monitoring," *Science*, vol. 286, no. 5439, pp. 531–537, 1999.

[6] C. Cortes and V. Vapnik, "Support-vector networks," *Mach. Learn.*, vol. 20, no. 3, pp. 273–297, 1995.

[7] L. Breiman, "Random forests," *Mach. Learn.*, vol. 45, no. 1, pp. 5–32, 2001.

[8] The Cancer Genome Atlas Research Network, "Comprehensive molecular portraits of human breast tumours," *Nature*, vol. 490, pp. 61–70, 2012.

[9] M. Ringnér, "What is principal component analysis?" *Nat. Biotechnol.*, vol. 26, no. 3, pp. 303–304, 2008.

[10] L. van der Maaten and G. Hinton, "Visualizing data using t-SNE," *J. Mach. Learn. Res.*, vol. 9, pp. 2579–2605, 2008.

[11] L. McInnes, J. Healy, and J. Melville, "UMAP: Uniform manifold approximation and projection for dimension reduction," *arXiv:1802.03426*, 2018.

[12] J. Way and C. S. Greene, "Extracting a biologically relevant latent space from cancer transcriptomics with variational autoencoders," *Pac. Symp. Biocomput.*, vol. 23, pp. 80–91, 2018.

[13] D. W. Hosmer, S. Lemeshow, and R. X. Sturdivant, *Applied Logistic Regression*, 3rd ed. Wiley, 2013.

[14] Y. LeCun, Y. Bengio, and G. Hinton, "Deep learning," *Nature*, vol. 521, pp. 436–444, 2015.

[15] M. J. Goldman et al., "Visualizing and exploring cancer genomics data with the UCSC Xena platform," *Nat. Biotechnol.*, vol. 38, no. 6, pp. 654–661, 2020.

---

## Appendix A: Dataset Access and Reproducibility

The dataset used in this study is freely accessible without any institutional credentials:

```
# Gene Expression (RSEM normalized, log2(x+1), ~64 MB)
https://tcga-xena-hub.s3.us-east-1.amazonaws.com/download/TCGA.BRCA.sampleMap%2FHiSeqV2.gz

# Clinical/Phenotype Data (~1.7 MB)
https://tcga-xena-hub.s3.us-east-1.amazonaws.com/download/TCGA.BRCA.sampleMap/BRCA_clinicalMatrix
```

**Preprocessing Steps:**
1. Log2-reversal: `x_norm = 2^(x_log2) - 1`
2. Log1p transformation: `x_log = log(1 + x_norm)`
3. Variance-based gene selection: Top 1,000 genes by variance (fitted on training set only)
4. StandardScaler (zero mean, unit variance)
5. PCA: 30 principal components

**Code Availability:** All code is available in the accompanying Jupyter notebook and can be executed on Google Colab without any special hardware or credentials.
