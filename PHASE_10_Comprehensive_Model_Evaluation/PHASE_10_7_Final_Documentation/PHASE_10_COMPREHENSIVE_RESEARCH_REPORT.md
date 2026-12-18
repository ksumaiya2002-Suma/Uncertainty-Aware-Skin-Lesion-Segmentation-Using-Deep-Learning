
# PHASE 10 — COMPREHENSIVE EVALUATION REPORT

## Project
Uncertainty-Aware Skin-Lesion Segmentation Using Deep Learning

## 1. Objective

Phase 10 evaluates the segmentation performance of three models:
- Baseline U-Net
- Attention U-Net
- ResNet34 Attention U-Net V2

The evaluation uses saved predictions and ground-truth masks.
No additional model training was performed.

## 2. Evaluation Components

1. Evaluation environment and artifact verification
2. Pixel-wise and confusion-matrix metrics
3. Boundary evaluation (HD95 and ASSD)
4. Threshold sensitivity analysis
5. Lesion-size-wise performance analysis
6. Qualitative model comparison
7. Final dashboard and research documentation

## 3. Dataset and Evaluation Protocol

Validation images: 100

Image dimensions: 512 × 512

Common segmentation threshold: 0.5 for the fixed-threshold
evaluation steps.

Three models were evaluated using aligned predictions and
ground-truth masks.

## 4. Pixel-Level Evaluation

| model                       |   threshold |   total_pixels |      TP |       TN |     FP |      FN |   accuracy |   sensitivity |   specificity |   precision |   f1_score |   balanced_accuracy |   error_rate |
|:----------------------------|------------:|---------------:|--------:|---------:|-------:|--------:|-----------:|--------------:|--------------:|------------:|-----------:|--------------------:|-------------:|
| Baseline U-Net              |         0.5 |       26214400 | 4065909 | 20283074 | 707466 | 1157951 |   0.92884  |      0.778334 |      0.966296 |    0.851789 |   0.813407 |            0.872315 |    0.07116   |
| Attention U-Net             |         0.5 |       26214400 | 4196166 | 20187429 | 803111 | 1027694 |   0.93016  |      0.803269 |      0.961739 |    0.839355 |   0.820916 |            0.882504 |    0.0698397 |
| ResNet34 Attention U-Net V2 |         0.5 |       26214400 | 4887045 | 20140683 | 849857 |  336815 |   0.954732 |      0.935524 |      0.959512 |    0.851861 |   0.891735 |            0.947518 |    0.0452679 |

Note: These are pooled global pixel-level metrics.
They must not be confused with per-image average metrics
reported in earlier phases.

## 5. Boundary Evaluation

| model                       |   images_total |   valid_images |   both_empty |   one_empty |   HD95_mean_pixels |   HD95_median_pixels |   HD95_std_pixels |   ASSD_mean_pixels |   ASSD_median_pixels |   ASSD_std_pixels |
|:----------------------------|---------------:|---------------:|-------------:|------------:|-------------------:|---------------------:|------------------:|-------------------:|---------------------:|------------------:|
| Baseline U-Net              |            100 |             99 |            0 |           1 |            65.8081 |              48.3322 |           61.1588 |            21.9684 |             12.7467  |           22.207  |
| Attention U-Net             |            100 |             99 |            0 |           1 |            61.7132 |              36.9086 |           59.4844 |            21.2259 |             13.581   |           21.2885 |
| ResNet34 Attention U-Net V2 |            100 |            100 |            0 |           0 |            33.3099 |              20.9845 |           30.7284 |            12.8686 |              9.69071 |           10.7147 |

HD95 and ASSD are measured in pixels, not physical units.
One-empty cases were handled according to the documented
boundary evaluation policy.

## 6. Threshold Sensitivity

| model                       |   threshold |      TP |       TN |      FP |      FN |   accuracy |   sensitivity |   specificity |   precision |     dice |   f1_score |      iou |   balanced_accuracy |   error_rate |
|:----------------------------|------------:|--------:|---------:|--------:|--------:|-----------:|--------------:|--------------:|------------:|---------:|-----------:|---------:|--------------------:|-------------:|
| Baseline U-Net              |         0.3 | 4206818 | 20081301 |  909239 | 1017042 |   0.926518 |      0.805308 |      0.956683 |    0.822277 | 0.813704 |   0.813704 | 0.68592  |            0.880996 |    0.0734818 |
| Baseline U-Net              |         0.4 | 4134502 | 20192689 |  797851 | 1089358 |   0.928009 |      0.791465 |      0.96199  |    0.838241 | 0.814182 |   0.814182 | 0.686599 |            0.876727 |    0.0719913 |
| Baseline U-Net              |         0.5 | 4065909 | 20283074 |  707466 | 1157951 |   0.92884  |      0.778334 |      0.966296 |    0.851789 | 0.813407 |   0.813407 | 0.685497 |            0.872315 |    0.07116   |
| Baseline U-Net              |         0.6 | 3997706 | 20363944 |  626596 | 1226154 |   0.929323 |      0.765278 |      0.970149 |    0.864499 | 0.811868 |   0.811868 | 0.683315 |            0.867713 |    0.0706768 |
| Baseline U-Net              |         0.7 | 3918368 | 20455190 |  535350 | 1305492 |   0.929777 |      0.750091 |      0.974496 |    0.879797 | 0.809783 |   0.809783 | 0.680366 |            0.862293 |    0.0702225 |
| Attention U-Net             |         0.3 | 4339563 | 19964066 | 1026474 |  884297 |   0.92711  |      0.83072  |      0.951098 |    0.808709 | 0.819567 |   0.819567 | 0.694293 |            0.890909 |    0.0728901 |
| Attention U-Net             |         0.4 | 4268443 | 20087085 |  903455 |  955417 |   0.92909  |      0.817105 |      0.956959 |    0.825315 | 0.821189 |   0.821189 | 0.696625 |            0.887032 |    0.0709103 |
| Attention U-Net             |         0.5 | 4196166 | 20187429 |  803111 | 1027694 |   0.93016  |      0.803269 |      0.961739 |    0.839355 | 0.820916 |   0.820916 | 0.696231 |            0.882504 |    0.0698397 |
| Attention U-Net             |         0.6 | 4110913 | 20287190 |  703350 | 1112947 |   0.930714 |      0.786949 |      0.966492 |    0.853903 | 0.81906  |   0.81906  | 0.693566 |            0.876721 |    0.0692862 |
| Attention U-Net             |         0.7 | 4001951 | 20394230 |  596310 | 1221909 |   0.93064  |      0.766091 |      0.971591 |    0.870318 | 0.814885 |   0.814885 | 0.6876   |            0.868841 |    0.0693596 |
| ResNet34 Attention U-Net V2 |         0.3 | 4963478 | 19928333 | 1062207 |  260382 |   0.949547 |      0.950155 |      0.949396 |    0.82372  | 0.882432 |   0.882432 | 0.7896   |            0.949776 |    0.0504528 |
| ResNet34 Attention U-Net V2 |         0.4 | 4922027 | 20049571 |  940969 |  301833 |   0.952591 |      0.94222  |      0.955172 |    0.839507 | 0.887903 |   0.887903 | 0.798404 |            0.948696 |    0.0474091 |
| ResNet34 Attention U-Net V2 |         0.5 | 4887045 | 20140683 |  849857 |  336815 |   0.954732 |      0.935524 |      0.959512 |    0.851861 | 0.891735 |   0.891735 | 0.804622 |            0.947518 |    0.0452679 |
| ResNet34 Attention U-Net V2 |         0.6 | 4843502 | 20238203 |  752337 |  380358 |   0.956791 |      0.927188 |      0.964158 |    0.865554 | 0.895312 |   0.895312 | 0.810466 |            0.945673 |    0.0432089 |
| ResNet34 Attention U-Net V2 |         0.7 | 4782766 | 20358753 |  631787 |  441094 |   0.959073 |      0.915562 |      0.969901 |    0.883317 | 0.89915  |   0.89915  | 0.816778 |            0.942732 |    0.0409272 |

The selected best threshold is the best among the tested
validation thresholds only. It is not established as a
universal or independently validated optimum.

## 7. Lesion-Size-Wise Analysis

| model                       | lesion_size_group   |   dice_mean |   dice_std |   dice_median |   iou_mean |   iou_std |   iou_median |   sensitivity_mean |   sensitivity_std |   sensitivity_median |   specificity_mean |   specificity_std |   specificity_median |   precision_mean |   precision_std |   precision_median |   accuracy_mean |   accuracy_std |   accuracy_median |
|:----------------------------|:--------------------|------------:|-----------:|--------------:|-----------:|----------:|-------------:|-------------------:|------------------:|---------------------:|-------------------:|------------------:|---------------------:|-----------------:|----------------:|-------------------:|----------------:|---------------:|------------------:|
| Attention U-Net             | Large               |    0.814796 |  0.159696  |      0.898035 |   0.713781 | 0.202444  |     0.814981 |           0.808259 |         0.243913  |             0.920555 |           0.939301 |         0.0590389 |             0.961133 |         0.891866 |       0.0983243 |           0.917731 |        0.870003 |      0.119918  |          0.917273 |
| Attention U-Net             | Medium              |    0.844469 |  0.190445  |      0.918101 |   0.763893 | 0.212483  |     0.848601 |           0.872882 |         0.228098  |             0.988057 |           0.969115 |         0.0297412 |             0.976476 |         0.842672 |       0.188042  |           0.903446 |        0.951723 |      0.0544315 |          0.974354 |
| Attention U-Net             | Small               |    0.82     |  0.225054  |      0.914622 |   0.739194 | 0.2435    |     0.842675 |           0.926141 |         0.192261  |             0.997198 |           0.97204  |         0.0633243 |             0.991445 |         0.763127 |       0.246459  |           0.847311 |        0.970577 |      0.0604329 |          0.991573 |
| Baseline U-Net              | Large               |    0.801163 |  0.185239  |      0.863322 |   0.700637 | 0.217993  |     0.759632 |           0.774923 |         0.258612  |             0.854704 |           0.955894 |         0.0388634 |             0.959641 |         0.910111 |       0.0749722 |           0.915081 |        0.867541 |      0.12427   |          0.91894  |
| Baseline U-Net              | Medium              |    0.8341   |  0.197097  |      0.90007  |   0.750034 | 0.215969  |     0.818298 |           0.865901 |         0.24051   |             0.984169 |           0.970197 |         0.024656  |             0.973475 |         0.830954 |       0.184747  |           0.860331 |        0.95138  |      0.0478374 |          0.966835 |
| Baseline U-Net              | Small               |    0.793404 |  0.220404  |      0.870047 |   0.699272 | 0.239433  |     0.769985 |           0.923032 |         0.198424  |             0.999191 |           0.971382 |         0.0451082 |             0.98607  |         0.719681 |       0.236788  |           0.780524 |        0.969456 |      0.0437641 |          0.982941 |
| ResNet34 Attention U-Net V2 | Large               |    0.900825 |  0.0623368 |      0.925706 |   0.824931 | 0.0979788 |     0.86169  |           0.929609 |         0.11423   |             0.991396 |           0.932126 |         0.0560794 |             0.937657 |         0.892112 |       0.0939735 |           0.90549  |        0.926972 |      0.0472601 |          0.938507 |
| ResNet34 Attention U-Net V2 | Medium              |    0.885768 |  0.0751635 |      0.914785 |   0.802281 | 0.112283  |     0.842954 |           0.963387 |         0.0942992 |             0.998402 |           0.955199 |         0.0460234 |             0.970671 |         0.835914 |       0.114525  |           0.852155 |        0.95712  |      0.0359052 |          0.966049 |
| ResNet34 Attention U-Net V2 | Small               |    0.864139 |  0.119811  |      0.890199 |   0.77657  | 0.156224  |     0.802125 |           0.972957 |         0.0855444 |             0.999788 |           0.981292 |         0.0225985 |             0.985112 |         0.796443 |       0.15622   |           0.802125 |        0.980945 |      0.0216098 |          0.986328 |

Lesion-size categories are dataset-specific rank tertiles
based on ground-truth lesion area. They are not clinical
size categories.

## 8. Qualitative Analysis

Representative small, medium and large lesion comparisons
are included in the final dashboard.

These examples illustrate model behaviour and should not
be interpreted as a substitute for quantitative evaluation.

## 9. Methodological Limitations

- Evaluation uses the available 100-image validation set.
- No independent external test set is included.
- Boundary distances are measured in pixels.
- Threshold selection is based on tested validation thresholds.
- Lesion-size groups are dataset-specific.
- Qualitative figures show representative examples only.

## 10. Training and Checkpoint Integrity

No training was performed during Phase 10 final documentation.
No model checkpoints were modified.

## 11. Conclusion

Phase 10 consolidates pixel-level, boundary, threshold,
lesion-size and qualitative evaluation results for all
three segmentation models.

The results provide a comprehensive validation-set
comparison. Generalization to independent clinical datasets
requires further external validation.
