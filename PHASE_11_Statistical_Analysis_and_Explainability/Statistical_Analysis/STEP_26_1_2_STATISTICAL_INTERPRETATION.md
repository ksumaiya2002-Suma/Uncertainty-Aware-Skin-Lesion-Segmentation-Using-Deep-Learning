# PHASE 11 — STATISTICAL INTERPRETATION

## 1. Objective

Interpret the previously computed paired statistical comparisons and model-wise confidence intervals.

No statistical tests were recalculated in this step.

## 2. Paired Statistical Comparisons

| metric   | model_a         | model_b                     |   mean_model_a |   mean_model_b |   mean_paired_difference_b_minus_a |   wilcoxon_statistic |    p_value |   bootstrap_95_ci_lower |   bootstrap_95_ci_upper |   paired_images |   holm_adjusted_p_value | significant_after_holm_0_05   |
|:---------|:----------------|:----------------------------|---------------:|---------------:|-----------------------------------:|---------------------:|-----------:|------------------------:|------------------------:|----------------:|------------------------:|:------------------------------|
| DICE     | Baseline U-Net  | Attention U-Net             |       0.809469 |       0.826302 |                          0.0168322 |                 1813 | 0.0208565  |              0.00374836 |               0.0326571 |             100 |              0.0625695  | False                         |
| DICE     | Baseline U-Net  | ResNet34 Attention U-Net V2 |       0.809469 |       0.883741 |                          0.0742715 |                 1589 | 0.00128965 |              0.0427687  |               0.109307  |             100 |              0.00702779 | True                          |
| DICE     | Attention U-Net | ResNet34 Attention U-Net V2 |       0.826302 |       0.883741 |                          0.0574393 |                 1886 | 0.028014   |              0.0278229  |               0.0907554 |             100 |              0.0625695  | False                         |
| IOU      | Baseline U-Net  | Attention U-Net             |       0.716478 |       0.738695 |                          0.0222164 |                 1741 | 0.0104109  |              0.00626839 |               0.0402114 |             100 |              0.0416438  | True                          |
| IOU      | Baseline U-Net  | ResNet34 Attention U-Net V2 |       0.716478 |       0.801484 |                          0.0850057 |                 1581 | 0.0011713  |              0.0492098  |               0.124281  |             100 |              0.00702779 | True                          |
| IOU      | Attention U-Net | ResNet34 Attention U-Net V2 |       0.738695 |       0.801484 |                          0.0627893 |                 1911 | 0.034761   |              0.0283682  |               0.100008  |             100 |              0.0625695  | False                         |

## 3. Interpretation of Paired Tests

- ResNet34 Attention U-Net V2 shows statistically significant Dice and IoU improvements over Baseline U-Net after Holm correction.
- Attention U-Net shows statistically significant IoU improvement over Baseline U-Net, but its Dice comparison does not remain significant after Holm correction.
- ResNet34 Attention U-Net V2 has higher observed Dice and IoU than Attention U-Net, but neither comparison remains statistically significant after Holm correction.

## 4. Model-Wise Confidence Intervals

| model                       |   validation_images |   dice_mean |   dice_std |   dice_ci_lower |   dice_ci_upper |   iou_mean |   iou_std |   iou_ci_lower |   iou_ci_upper |   precision_mean |   precision_std |   precision_ci_lower |   precision_ci_upper |   recall_mean |   recall_std |   recall_ci_lower |   recall_ci_upper |   dice_rank |   iou_rank |
|:----------------------------|--------------------:|------------:|-----------:|----------------:|----------------:|-----------:|----------:|---------------:|---------------:|-----------------:|----------------:|---------------------:|---------------------:|--------------:|-------------:|------------------:|------------------:|------------:|-----------:|
| Baseline U-Net              |                 100 |    0.809469 |   0.200006 |        0.769225 |        0.846438 |   0.716478 |  0.223606 |       0.67094  |       0.758622 |         0.831118 |        0.174999 |             0.795541 |             0.863092 |      0.853843 |    0.239772  |          0.804034 |          0.897976 |           3 |          3 |
| Attention U-Net             |                 100 |    0.826302 |   0.191732 |        0.786855 |        0.861077 |   0.738695 |  0.218722 |       0.694402 |       0.779698 |         0.843119 |        0.174088 |             0.807216 |             0.874791 |      0.868506 |    0.225719  |          0.822737 |          0.90916  |           2 |          2 |
| ResNet34 Attention U-Net V2 |                 100 |    0.883741 |   0.089397 |        0.865245 |        0.90018  |   0.801484 |  0.124744 |       0.775983 |       0.824759 |         0.841969 |        0.129    |             0.815745 |             0.86605  |      0.955073 |    0.0996906 |          0.934333 |          0.973031 |           1 |          1 |

## 5. Main Finding

ResNet34 Attention U-Net V2 achieves the highest observed mean Dice and IoU among the three evaluated models. Its improvement over Baseline U-Net is statistically significant for both metrics under the reported paired testing procedure.

## 6. Limitations

- Comparisons use 100 paired validation images.
- Statistical significance does not establish clinical utility.
- The ResNet34 V2 versus Attention U-Net comparison is not statistically significant after Holm correction.
- Independent external validation remains necessary.
- Confidence intervals reflect the reported bootstrap procedure and should not be interpreted as external generalization guarantees.

## 7. Integrity

- Statistical tests recalculated: NO
- Training performed: NO
- Checkpoints modified: NO

Generated: 2026-11-18T13:53:52.020053