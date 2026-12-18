# PHASE 8 — COMPLETE RESEARCH ANALYSIS



## Uncertainty-Aware Skin-Lesion Segmentation Using Deep Learning



**Framework:** PyTorch



**Models:** Baseline U-Net, Attention U-Net, ResNet34 Attention U-Net V2



**Dataset:** ISIC 2018 Task 1



**Analysis stage:** Phase 8



**Final verification:** STEP 23.49 — PASS



**Report generation date:** 15 November 2026



---



# 1. Introduction


The objective of Phase 8 was to conduct controlled model training,
common validation evaluation, quantitative comparison, and statistical
analysis of three deep-learning architectures for skin-lesion
segmentation.

The three evaluated architectures were:

1. Baseline U-Net
2. Attention U-Net
3. ResNet34 Attention U-Net V2

The purpose was to determine how the attention mechanism and the
ResNet34 encoder-based architecture performed relative to the baseline
segmentation architecture.

Phase 8 also established a common validation protocol so that all
three models could be evaluated using the same validation images,
metric definitions, and decision threshold.

The analysis combines recorded training histories, common validation
metrics, per-image results, paired statistical tests, and bootstrap
confidence intervals.


# 2. Experimental Setup and Dataset


The common validation evaluation used 100 validation images from the
ISIC 2018 Task 1 validation dataset.

The three models were evaluated independently on the same 100 images,
producing 300 model-image evaluation records.

The evaluation used:

- Validation batch size: 4
- Number of validation batches: 25
- Validation augmentation: Identity
- Prediction threshold: 0.5
- Device used for the common evaluation: NVIDIA Tesla T4
- Training during common evaluation: No
- Checkpoint modification during evaluation: No

Using the same validation samples allows paired comparisons between
model predictions at the image level.



### Evaluation metrics

The evaluation included:

- BCE Loss
- Soft Dice Loss
- Dice coefficient
- Intersection over Union (IoU)
- Precision
- Recall
- F1 score

The reported common comparison uses the mean of per-image metrics.
Therefore, the values should be interpreted as per-image average
performance, rather than as metrics computed from one pooled
global confusion matrix.


# 3. Model Architecture and Complexity

| Model                       |   Parameters | Training status in Phase 8             |   Best checkpoint epoch |
|:----------------------------|-------------:|:---------------------------------------|------------------------:|
| Baseline U-Net              |      7763041 | Existing baseline checkpoint evaluated |                       7 |
| Attention U-Net             |      7851533 | 10 epochs trained                      |                       7 |
| ResNet34 Attention U-Net V2 |     24701389 | 10 epochs trained                      |                       8 |


The Baseline U-Net contains 7,763,041 parameters.

The Attention U-Net contains 7,851,533 parameters, representing an
increase of 88,492 parameters, approximately 1.14%, relative to the
baseline.

The ResNet34 Attention U-Net V2 contains 24,701,389 parameters.
Its encoder is based on ResNet34, with attention gates in the decoder
path.

The V2 encoder was initialized using verified pretrained ResNet34
weights. The exact encoder tensor matching was verified before
training.


# 4. Baseline U-Net Evaluation


The existing Baseline U-Net checkpoint was evaluated in Phase 8.
The baseline was not retrained during this phase.

The selected baseline checkpoint corresponded to epoch 7 of the
previous baseline training run.

The common evaluation produced the following results:


| model          |   bce_loss |   soft_dice_loss |     dice |      iou |   precision |   recall |       f1 |
|:---------------|-----------:|-----------------:|---------:|---------:|------------:|---------:|---------:|
| Baseline U-Net |   0.218506 |         0.221594 | 0.809469 | 0.716478 |    0.831118 | 0.853843 | 0.809469 |


The baseline provides the reference point for evaluating the effect
of the attention-based architectures.

Its common validation Dice score was 0.809469, and its IoU was
0.716478.


# 5. Attention U-Net Training and Evaluation


The Attention U-Net was trained for 10 epochs using the controlled
Phase 8 training configuration.

Its architecture includes four attention gates and preserves the
raw-logit output required by the segmentation loss.

The best checkpoint was selected at epoch 7 based on validation loss.

### Attention U-Net epoch-wise training history


|   epoch |   train_loss |   train_dice |   train_iou |   val_loss |   val_dice |   val_iou |
|--------:|-------------:|-------------:|------------:|-----------:|-----------:|----------:|
|       1 |     0.470318 |     0.686558 |    0.522716 |   0.368575 |   0.73754  |  0.584209 |
|       2 |     0.342211 |     0.764747 |    0.619102 |   0.276091 |   0.799618 |  0.666136 |
|       3 |     0.276564 |     0.790345 |    0.653364 |   0.234885 |   0.811598 |  0.682932 |
|       4 |     0.238812 |     0.809299 |    0.679682 |   0.255743 |   0.792811 |  0.656741 |
|       5 |     0.218293 |     0.817437 |    0.691242 |   0.247585 |   0.788548 |  0.650911 |
|       6 |     0.205326 |     0.821592 |    0.697205 |   0.22845  |   0.798171 |  0.66413  |
|       7 |     0.192715 |     0.829632 |    0.708865 |   0.210309 |   0.820918 |  0.696235 |
|       8 |     0.189674 |     0.832247 |    0.712691 |   0.231057 |   0.806043 |  0.675102 |
|       9 |     0.184335 |     0.835507 |    0.717485 |   0.249704 |   0.800228 |  0.666983 |
|      10 |     0.179711 |     0.839819 |    0.723869 |   0.247247 |   0.799447 |  0.665898 |


The best validation loss was 0.2103088 at epoch 7.
The corresponding validation Dice was 0.8209178 and validation IoU
was 0.6962346.

The common evaluation produced a mean per-image Dice of 0.826302
and IoU of 0.738695.

The common evaluation and training-history metrics are distinct
measurement outputs. The common evaluation values are used for
cross-model comparison in this report.


# 6. ResNet34 Attention U-Net V2 Training and Evaluation


ResNet34 Attention U-Net V2 uses a ResNet34 encoder and attention
gates in the decoder architecture.

The pretrained encoder weights were loaded and verified before
training. The model was then trained for 10 epochs.

The best checkpoint was selected at epoch 8 based on validation loss.


|   epoch |   train_loss |   train_dice |   train_iou |   val_loss |   val_dice |   val_iou |
|--------:|-------------:|-------------:|------------:|-----------:|-----------:|----------:|
|       1 |     0.448023 |     0.811983 |    0.683478 |   0.327924 |   0.840424 |  0.724768 |
|       2 |     0.308233 |     0.876195 |    0.779668 |   0.234185 |   0.862682 |  0.758523 |
|       3 |     0.224985 |     0.886171 |    0.795608 |   0.189764 |   0.858984 |  0.752824 |
|       4 |     0.17196  |     0.892577 |    0.805994 |   0.170509 |   0.872332 |  0.773572 |
|       5 |     0.140905 |     0.897678 |    0.814352 |   0.154603 |   0.869039 |  0.768407 |
|       6 |     0.124117 |     0.899737 |    0.817748 |   0.148523 |   0.876211 |  0.779693 |
|       7 |     0.112591 |     0.90559  |    0.827468 |   0.15812  |   0.864294 |  0.761019 |
|       8 |     0.105876 |     0.90777  |    0.831116 |   0.129024 |   0.891727 |  0.80461  |
|       9 |     0.103275 |     0.907858 |    0.831264 |   0.131916 |   0.876838 |  0.780688 |
|      10 |     0.098912 |     0.91164  |    0.837626 |   0.137376 |   0.882416 |  0.789575 |


The best validation loss was 0.1290244 at epoch 8.
The corresponding validation Dice was 0.8917270 and validation IoU
was 0.8046095.

The common validation evaluation produced a mean per-image Dice of
0.883741 and IoU of 0.801484.


# 7. Common Three-Model Validation Results

| model                       |   bce_loss |   soft_dice_loss |     dice |      iou |   precision |   recall |       f1 |
|:----------------------------|-----------:|-----------------:|---------:|---------:|------------:|---------:|---------:|
| Baseline U-Net              |   0.218506 |         0.221594 | 0.809469 | 0.716478 |    0.831118 | 0.853843 | 0.809469 |
| Attention U-Net             |   0.215546 |         0.205072 | 0.826302 | 0.738695 |    0.843119 | 0.868506 | 0.826301 |
| ResNet34 Attention U-Net V2 |   0.122233 |         0.135816 | 0.883741 | 0.801484 |    0.841969 | 0.955073 | 0.88374  |


### 7.1 Dice comparison

ResNet34 Attention U-Net V2 achieved the highest mean Dice score
among the three evaluated models.

The Dice scores were:

- Baseline U-Net: 0.809469
- Attention U-Net: 0.826302
- ResNet34 Attention U-Net V2: 0.883741

The improvement of ResNet34 V2 over the baseline was approximately
0.074272 in absolute Dice score.

The improvement over Attention U-Net was approximately 0.057439.

### 7.2 IoU comparison

The IoU scores were:

- Baseline U-Net: 0.716478
- Attention U-Net: 0.738695
- ResNet34 Attention U-Net V2: 0.801484

ResNet34 V2 achieved the highest mean IoU.

### 7.3 Precision and recall

The highest precision was obtained by:

**Attention U-Net**, with precision 0.843119.

The highest recall was obtained by:

**ResNet34 Attention U-Net V2**, with recall 0.955073.

The V2 model's high recall indicates that it detected a greater
proportion of positive lesion pixels under the chosen evaluation
threshold. However, its precision was not the highest, so the
recall improvement should not be interpreted as a universal
improvement across all error types.

### 7.4 Loss comparison

ResNet34 V2 achieved the lowest common evaluation BCE Loss and
Soft Dice Loss among the three models.

These losses were:

- BCE Loss: 0.122233
- Soft Dice Loss: 0.135816

The common evaluation losses are reported separately and should not
be confused with the combined training objective.


# 8. Paired Statistical Comparison


Paired statistical analysis was performed using the per-image
validation results.

The same validation images were compared between each pair of
models.

The Wilcoxon signed-rank test was used for paired comparisons.
Holm correction was applied to adjust p-values for multiple
comparisons.

The significance threshold was 0.05.


| metric   | model_a         | model_b                     |   mean_paired_difference_b_minus_a |   p_value |   holm_adjusted_p_value |   bootstrap_95_ci_lower |   bootstrap_95_ci_upper | significant_after_holm_0_05   |
|:---------|:----------------|:----------------------------|-----------------------------------:|----------:|------------------------:|------------------------:|------------------------:|:------------------------------|
| DICE     | Baseline U-Net  | Attention U-Net             |                           0.016832 |  0.020857 |                0.06257  |                0.003748 |                0.032657 | False                         |
| DICE     | Baseline U-Net  | ResNet34 Attention U-Net V2 |                           0.074272 |  0.00129  |                0.007028 |                0.042769 |                0.109307 | True                          |
| DICE     | Attention U-Net | ResNet34 Attention U-Net V2 |                           0.057439 |  0.028014 |                0.06257  |                0.027823 |                0.090755 | False                         |
| IOU      | Baseline U-Net  | Attention U-Net             |                           0.022216 |  0.010411 |                0.041644 |                0.006268 |                0.040211 | True                          |
| IOU      | Baseline U-Net  | ResNet34 Attention U-Net V2 |                           0.085006 |  0.001171 |                0.007028 |                0.04921  |                0.124281 | True                          |
| IOU      | Attention U-Net | ResNet34 Attention U-Net V2 |                           0.062789 |  0.034761 |                0.06257  |                0.028368 |                0.100008 | False                         |


### 8.1 ResNet34 V2 versus Baseline U-Net

For Dice, the mean paired improvement was:

0.074272.

The Holm-adjusted p-value was 0.007028, which is below 0.05.

The 95% paired bootstrap confidence interval was:

[0.042769, 0.109307].

For IoU, the mean paired improvement was:

0.085006.

The Holm-adjusted p-value was 0.007028.

The 95% paired bootstrap confidence interval was:

[0.049210, 0.124281].

Therefore, the observed ResNet34 V2 improvement over Baseline
U-Net was statistically significant for both Dice and IoU after
Holm correction.

### 8.2 Attention U-Net versus Baseline U-Net

The Dice comparison had an unadjusted p-value of 0.020857,
but its Holm-adjusted p-value was 0.062570.

Therefore, the Dice difference did not meet the 0.05 significance
threshold after correction.

The IoU comparison had a Holm-adjusted p-value of 0.041644
and was statistically significant.

### 8.3 ResNet34 V2 versus Attention U-Net

The Dice comparison had a Holm-adjusted p-value of 0.062570.

The IoU comparison also had a Holm-adjusted p-value of 0.062570.

Both values are above 0.05.

Therefore, the observed improvement of ResNet34 V2 over Attention
U-Net was not statistically significant after Holm correction
in this validation experiment.

This distinction is important: the highest mean score does not
automatically establish a statistically significant improvement
over every competing model.


# 9. Bootstrap Confidence Interval Analysis


Bootstrap confidence intervals were calculated using 10,000
resamples for each model-wise metric.

The confidence level was 95%.


| model                       |   dice_mean |   dice_std |   dice_ci_lower |   dice_ci_upper |   iou_mean |   iou_ci_lower |   iou_ci_upper |
|:----------------------------|------------:|-----------:|----------------:|----------------:|-----------:|---------------:|---------------:|
| Baseline U-Net              |    0.809469 |   0.200006 |        0.769225 |        0.846438 |   0.716478 |       0.67094  |       0.758622 |
| Attention U-Net             |    0.826302 |   0.191732 |        0.786855 |        0.861077 |   0.738695 |       0.694402 |       0.779698 |
| ResNet34 Attention U-Net V2 |    0.883741 |   0.089397 |        0.865245 |        0.90018  |   0.801484 |       0.775983 |       0.824759 |


ResNet34 V2 achieved the highest mean Dice and IoU and had the
highest lower and upper confidence limits among the reported
model-wise intervals.

Its Dice confidence interval was approximately:

[0.865245, 0.900180].

Its IoU confidence interval was approximately:

[0.775983, 0.824759].

These intervals describe bootstrap uncertainty in the mean
per-image metrics on the available validation sample.

They are not a guarantee of performance on an independent
external dataset.


# 10. Model Complexity and Performance Trade-offs


The Attention U-Net increased the parameter count only modestly
relative to the baseline.

The ResNet34 V2 architecture was substantially larger, with
24,701,389 parameters.

The V2 architecture achieved the highest Dice and IoU scores,
but this performance came with increased model complexity.

The architecture comparison therefore involves a trade-off
between segmentation performance and model size.

A deployment decision should consider available memory, inference
latency, computational resources, and the intended clinical or
research application.

No inference-speed or deployment-latency benchmark was performed
in the reported Phase 8 results.


# 11. Critical Discussion


The results indicate that the three architectures behave
differently under the same common validation protocol.

The Baseline U-Net provides a reference performance level.

Attention U-Net produced a modest improvement in mean Dice and
IoU relative to the baseline. However, the paired statistical
results show that the Dice improvement did not remain significant
after Holm correction, while the IoU improvement did.

ResNet34 Attention U-Net V2 achieved the strongest mean Dice and
IoU values. Its improvements over the baseline were statistically
significant for both metrics after multiple-comparison correction.

The V2 model also achieved the highest recall. This may be useful
when missed lesion pixels are particularly undesirable. However,
the highest precision was obtained by Attention U-Net, showing
that the models exhibit different precision-recall behaviour.

The results support the use of the ResNet34 encoder and attention
decoder as a promising architecture for this segmentation task.
Nevertheless, the validation experiment alone is insufficient
to establish broad clinical generalization.


# 12. Limitations


The following limitations should be considered:

1. The common evaluation used 100 validation images.
2. The reported model comparison uses one validation split.
3. The report does not establish external-dataset generalization.
4. No independent multi-seed training experiment is included.
5. Statistical significance is conditional on the available
   validation sample and the selected evaluation procedure.
6. The ResNet34 V2 architecture has a substantially larger
   parameter count than the other two models.
7. No inference latency, memory footprint during deployment,
   or throughput benchmark is included.
8. Model-wise confidence intervals do not replace external
   validation.
9. Phase 8 performance comparison does not itself complete
   uncertainty quantification.
10. No clinical suitability or diagnostic claim can be inferred
    from these segmentation metrics alone.


# 13. Final Findings


The main findings of Phase 8 are:

1. All three models were evaluated using the same 100 validation
   images.

2. A total of 300 model-image records were produced.

3. ResNet34 Attention U-Net V2 achieved the highest mean Dice:
   0.883741.

4. ResNet34 Attention U-Net V2 achieved the highest mean IoU:
   0.801484.

5. Attention U-Net achieved the highest precision:
   0.843119.

6. ResNet34 Attention U-Net V2 achieved the highest recall:
   0.955073.

7. ResNet34 V2 was significantly better than Baseline U-Net
   for both Dice and IoU after Holm correction.

8. ResNet34 V2 was not significantly better than Attention U-Net
   after Holm correction for Dice or IoU.

9. All required Phase 8 artifacts passed the final integrity
   verification in STEP 23.49.


# 14. Conclusion


Phase 8 completed the controlled training of the Attention U-Net
and ResNet34 Attention U-Net V2 architectures, evaluation of the
existing Baseline U-Net checkpoint, common three-model validation,
paired statistical comparison, bootstrap confidence interval
analysis, and final artifact integrity verification.

Among the three evaluated models, ResNet34 Attention U-Net V2
achieved the highest mean Dice and IoU scores.

Its improvements over the Baseline U-Net were statistically
significant after Holm correction. However, its improvements
over Attention U-Net were not statistically significant after
the same correction.

The results identify ResNet34 Attention U-Net V2 as the strongest
performing model by mean Dice and IoU in the current validation
experiment.

This conclusion is restricted to the current validation data
and experimental setup. Further external validation, uncertainty
quantification, and robustness analysis are required before
making broader generalization claims.

**Final Phase 8 status: PASS.**


# Appendix A. Phase 8 Artifact Verification

The final verification report is stored at:

`PHASE_8/PHASE_8_49/STEP_23_49_FINAL_PHASE_8_VERIFICATION_REPORT.json`


The verification confirmed:

- Required artifacts: PASS
- JSON report validation: PASS
- Three-model common evaluation: PASS
- Metric finiteness: PASS
- Paired statistical analysis: PASS
- Bootstrap confidence intervals: PASS
- Checkpoint SHA256 verification: PASS
- Final Phase 8 status: PASS


# Appendix B. Dashboard

Interactive dashboard location:

`PHASE_8/PHASE_8_FINAL_DASHBOARD/PHASE_8_COMPLETE_INTERACTIVE_DASHBOARD.html`