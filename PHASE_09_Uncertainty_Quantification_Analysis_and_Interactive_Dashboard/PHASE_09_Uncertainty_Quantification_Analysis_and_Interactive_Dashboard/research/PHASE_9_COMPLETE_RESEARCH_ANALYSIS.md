# PHASE 9 — COMPLETE RESEARCH ANALYSIS

## Uncertainty-Aware Skin-Lesion Segmentation Using Deep Learning

### 1. Introduction

Phase 9 investigated uncertainty quantification for three previously
trained segmentation architectures: Baseline U-Net, Attention U-Net,
and ResNet34 Attention U-Net V2.

The objective was to determine whether predictive entropy and
test-time augmentation (TTA) variance can help distinguish incorrect
segmentation pixels from correctly segmented pixels.

No training or checkpoint modification was performed in Phase 9.

### 2. Experimental Setup

- Dataset: ISIC 2018 Task 1
- Validation images: 100
- Resolution: 512 × 512
- Models: 3
- TTA views: 4
- Prediction threshold: 0.5
- Framework: PyTorch
- GPU used for prediction generation: NVIDIA Tesla T4
- Total evaluated pixels per model: 26,214,400

All three models were evaluated on the same validation image IDs,
and prediction/ground-truth alignment checks passed.

### 3. Test-Time Augmentation Methodology

Four views were evaluated: original, horizontal flip, vertical flip,
and combined horizontal-vertical flip.

After inverse alignment, the four prediction maps were averaged.

Mean probability:

P_mean(x) = (1/K) * sum(P_k(x))

TTA variance:

V_TTA(x) = (1/K) * sum((P_k(x) - P_mean(x))^2)

K = 4.

TTA variance measures sensitivity to the selected transformations.
It is not a complete Bayesian epistemic uncertainty estimate.

### 4. Predictive Entropy

Normalized binary predictive entropy was calculated from the mean
TTA probability:

H(p) = -p*log2(p) - (1-p)*log2(1-p)

The normalized entropy ranges from 0 to 1.

Higher values indicate greater ambiguity in the predicted
foreground probability.

### 5. TTA and Predictive Entropy Results

| Model | Mean TTA Variance | Mean Predictive Entropy |
| --- | --- | --- |
| Baseline U-Net | 0.001791 | 0.140676 |
| Attention U-Net | 0.002535 | 0.142637 |
| ResNet34 Attention U-Net V2 | 0.003740 | 0.121121 |

ResNet34 Attention U-Net V2 had the lowest overall mean predictive
entropy, while showing the highest mean TTA variance.

These measurements capture different properties and should not
be interpreted as interchangeable.

### 6. Segmentation Error Methodology

Binary masks were generated from the mean TTA probability using
a threshold of 0.5.

An error pixel was defined as a disagreement between the binary
prediction and the ground-truth mask.

Pixel-wise segmentation error rate was computed across the complete
validation set for each model.

### 7. Main Quantitative Results

| Model | Segmentation Error Rate (%) | Entropy ROC-AUC | TTA Variance ROC-AUC |
| --- | --- | --- | --- |
| Baseline U-Net | 6.9570 | 0.870490 | 0.862286 |
| Attention U-Net | 6.8585 | 0.866218 | 0.857537 |
| ResNet34 Attention U-Net V2 | 4.1866 | 0.931990 | 0.925128 |

The lowest segmentation error rate was achieved by
ResNet34 Attention U-Net V2: 4.1866%.

The highest predictive entropy error-detection ROC-AUC was achieved
by ResNet34 Attention U-Net V2: 0.931990.

The highest TTA variance error-detection ROC-AUC was achieved
by ResNet34 Attention U-Net V2: 0.925128.

### 8. Correct vs Incorrect Pixel Analysis

#### Baseline U-Net

- Incorrect pixels: 1,823,735
- Segmentation error rate: 6.9570%
- Mean entropy, correct pixels: 0.118714
- Mean entropy, error pixels: 0.594043
- Mean TTA variance, correct pixels: 0.001251
- Mean TTA variance, error pixels: 0.012857
- Entropy error-detection ROC-AUC: 0.870490
- Variance error-detection ROC-AUC: 0.862286

#### Attention U-Net

- Incorrect pixels: 1,797,923
- Segmentation error rate: 6.8585%
- Mean entropy, correct pixels: 0.119944
- Mean entropy, error pixels: 0.658770
- Mean TTA variance, correct pixels: 0.001728
- Mean TTA variance, error pixels: 0.016654
- Entropy error-detection ROC-AUC: 0.866218
- Variance error-detection ROC-AUC: 0.857537

#### ResNet34 Attention U-Net V2

- Incorrect pixels: 1,097,495
- Segmentation error rate: 4.1866%
- Mean entropy, correct pixels: 0.101101
- Mean entropy, error pixels: 0.614213
- Mean TTA variance, correct pixels: 0.002854
- Mean TTA variance, error pixels: 0.022343
- Entropy error-detection ROC-AUC: 0.931990
- Variance error-detection ROC-AUC: 0.925128

### 9. Interpretation of Uncertainty Results

Across all three architectures, incorrectly segmented pixels had
higher mean predictive entropy and higher mean TTA variance than
correctly segmented pixels.

This indicates that the uncertainty indicators were associated with
segmentation errors in the evaluated validation set.

ResNet34 Attention U-Net V2 showed the strongest error discrimination
according to both ROC-AUC measures.

Predictive entropy achieved slightly higher ROC-AUC than TTA
variance for all three models.

### 10. ROC-AUC Evaluation

ROC-AUC evaluated whether higher uncertainty scores distinguish
incorrect from correct segmentation pixels.

The ROC-AUC analysis used 500,000 sampled pixels per model.

ROC-AUC measures discrimination, not probability calibration.
Statistical significance of between-model ROC-AUC differences
was not established in this phase.

### 11. Visualization Results

Six visualizations were generated:

1. Predictive entropy comparison.
2. TTA variance comparison.
3. ROC-AUC comparison.
4. Segmentation error rate comparison.
5. Predictive entropy and TTA variance maps.
6. Prediction versus ground truth versus error maps.

Representative validation image: ISIC_0021714.

The representative image is a qualitative example, not a substitute
for validation-set performance.

### 12. Key Findings

1. All three models successfully produced TTA uncertainty maps.
2. Error pixels had higher mean entropy than correct pixels.
3. Error pixels had higher mean TTA variance than correct pixels.
4. ResNet34 Attention U-Net V2 achieved the lowest pixel error rate.
5. ResNet34 Attention U-Net V2 achieved the highest error-detection
   ROC-AUC for both uncertainty indicators.
6. Entropy and TTA variance provide related but distinct
   uncertainty information.

### 13. Research Limitations

- Only one validation split containing 100 images was evaluated.
- Only four TTA transformations were used.
- ROC-AUC was calculated using sampled pixels.
- External dataset validation was not performed.
- Statistical significance of ROC-AUC differences was not tested.
- Probability calibration was not established.
- TTA variance does not provide a complete separation of epistemic
  and aleatoric uncertainty.
- Pixel-wise observations are spatially dependent, so the sampled
  pixels should not be treated as independent patient-level cases.

### 14. Conclusion

Phase 9 established a reproducible TTA-based uncertainty analysis
pipeline for three skin-lesion segmentation models.

The experiments demonstrated that predictive entropy and TTA
variance were higher in incorrectly segmented regions on average.

ResNet34 Attention U-Net V2 achieved the lowest observed pixel-wise
segmentation error rate and the highest uncertainty-based
error-detection ROC-AUC.

These findings support the use of uncertainty maps as indicators
of potentially unreliable predictions within the evaluated dataset.
They do not yet establish clinical reliability, generalization,
or calibrated predictive confidence.

### 15. Research Artifacts

- Phase 9 prediction tensors and ground-truth masks.
- TTA mean probability, variance, and entropy tensors.
- Uncertainty-error comparison CSV and JSON.
- Six research visualization figures.
- Phase 9 final dashboard HTML.

### 16. Documentation Status

Phase 9 research analysis generated from recorded experimental results.
Final phase completion remains subject to artifact verification
in Steps 24.7.2 and 24.7.3.
