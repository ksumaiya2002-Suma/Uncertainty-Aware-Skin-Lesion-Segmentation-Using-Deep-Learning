# Research Methodology

## Project Title

**Uncertainty-Aware Skin-Lesion Segmentation Using Deep Learning**

## 1. Dataset

The project uses the **ISIC 2018 Task 1** skin-lesion segmentation
dataset. The documented configuration contains 2,594 training images and
100 validation images. Input images are 512 × 512 RGB images, with
single-channel binary segmentation masks.

The validation set is used for project evaluation evidence. It is
**not** an independent external clinical test set.

## 2. Image Preprocessing

The selected strategy is dataset-specific RGB standardization.

-   Image format: RGB PNG, 8-bit unsigned integer.
-   Target size: 512 × 512 pixels.
-   Resizing: aspect-ratio-preserving.
-   Image padding: reflection padding.
-   Mask interpolation: nearest neighbour.
-   Mask padding: constant zero padding.
-   Mask values: background = 0; lesion = 255.

The documented channel statistics are:

  Channel          Mean   Standard deviation
  --------- ----------- --------------------
  Red         0.7104908            0.1708036
  Green       0.5471163            0.1711821
  Blue        0.5029740            0.1865350

After scaling RGB values to \[0, 1\], standardization is performed as:

`(RGB / 255 - mean) / std`

The configuration specifies that this is applied during PyTorch dataset
loading.

## 3. Data Augmentation

The documented initial training augmentation policy uses Albumentations
2.0.8.

### 3.1 Geometric transformations

  Transformation                Probability Configuration
  --------------------------- ------------- ---------------
  Horizontal flip                       0.5 ---
  Vertical flip                         0.5 ---
  Random 90-degree rotation             0.5 ---
  Rotation                              0.3 −15° to +15°

Rotation uses linear interpolation for images and nearest-neighbour
interpolation for masks. Constant border handling and zero fill are
configured.

### 3.2 Photometric transformations

  ------------------------------------------------------------------------
  Transformation                         Probability Configuration
  --------------------- ---------------------------- ---------------------
  Random brightness and                          0.3 Brightness and
  contrast                                           contrast limits: 0.1

  Hue, saturation and                            0.2 Hue: 5; saturation:
  value adjustment                                   8; value: 8

  Gaussian noise                                0.15 Standard-deviation
                                                     range: 0.01--0.03;
                                                     mean: 0

  Gaussian blur                                  0.1 Blur limit: 3
  ------------------------------------------------------------------------

Geometric transformations are synchronized between images and masks.
Photometric transformations are not applied to masks. Random
augmentation is enabled for training and disabled for validation and
test.

**Execution-scope note:** The evidence-bundle audit loaded the
augmentation configuration but did not load dataset images or masks and
did not apply augmentation. This section therefore describes the
configured policy, not proof that every transformation was applied in a
particular run.

## 4. Model Architectures

The documented experiments cover three segmentation models:

1.  Baseline U-Net
2.  Attention U-Net
3.  ResNet34 Attention U-Net V2

The ResNet34 Attention U-Net V2 uses an official ImageNet-pretrained
ResNet34 encoder.

## 5. Configured Training Protocol

  Setting                        Configured value
  ------------------------------ --------------------------
  Batch size                     4
  Maximum epochs                 30
  Early-stopping patience        8
  Early-stopping minimum delta   0.0001
  Random seed                    42
  Gradient clipping norm         1.0
  Mixed precision                Disabled
  Loss                           BCEWithLogits + SoftDice
  BCE / SoftDice weights         0.5 / 0.5
  Optimizer                      AdamW
  Learning rate                  0.0001
  Weight decay                   0.0001
  Scheduler                      ReduceLROnPlateau
  Scheduler mode                 Minimize validation loss
  Scheduler factor               0.5
  Scheduler patience             3
  Minimum learning rate          0.0000001
  Validation threshold           0.5

These values describe the configured protocol. They must not be confused
with the actual duration of each model's execution.

## 6. Actual Model Execution Evidence

### 6.1 Baseline U-Net

The baseline model was evaluated using an existing best checkpoint. The
evidence states that baseline training was not performed again during
the documented Phase 8 evaluation.

-   Validation images: 100
-   Threshold: 0.5
-   Checkpoint epoch: 7
-   Evaluation device: CUDA
-   GPU reported: NVIDIA Tesla T4
-   Strict checkpoint loading: successful

Reported mean-per-image metrics:

  Metric           Value
  ----------- ----------
  BCE loss      0.218506
  Dice          0.809469
  IoU           0.716478
  Precision     0.831118
  Recall        0.853843
  F1            0.809469

The evaluation record states that no training, backpropagation,
optimizer step, or checkpoint modification occurred during this
evaluation.

### 6.2 Attention U-Net

The training report records: - Training status: completed. - Epochs
completed: 10. - Best validation loss: 0.210309. - GPU reported: NVIDIA
Tesla T4.

A complete set of final validation segmentation metrics for this model
is not included in the supplied consolidated evidence section. Such
metrics should be added only after checking the corresponding evaluation
report.

### 6.3 ResNet34 Attention U-Net V2

The training report records: - Training status: completed. - Epochs
completed: 10. - Best epoch: 8. - Best validation loss: 0.129024. - Best
validation Dice in the training report: 0.891727. - Encoder
initialization: official ImageNet-pretrained ResNet34.

The reported Dice value is specifically identified as a training-report
value. It should not be silently substituted for a separately defined
final evaluation metric.

## 7. Evaluation Protocol

The documented baseline evaluation uses the 100-image validation set and
a probability threshold of 0.5. The baseline report records
mean-per-image metrics.

Metrics represented in the evidence include binary cross-entropy loss,
Dice coefficient, Intersection over Union (IoU), precision, recall, and
F1 score. Comparisons should use the same validation split,
preprocessing, threshold, and metric aggregation method wherever the
evaluation records confirm those settings.

## 8. Reproducibility and Evidence Handling

The evidence-bundle audit records that the dataset configuration,
preprocessing, augmentation, baseline evaluation, Attention U-Net
training report, and ResNet34 V2 training report were loaded.

The audit report records: - Source files modified: no. - Training
performed during the audit: no. - Checkpoints modified during the audit:
no. - Audit status: PASS.

The PASS status refers to the evidence-loading and integrity checks. It
does not mean that model training was rerun during the audit.

## 9. Methodological Scope and Limitations

1.  The 100-image validation set provides evidence about the project's
    validation images; it is not an independent external clinical test
    set.
2.  The configured maximum of 30 epochs is not the actual execution
    duration. The Attention U-Net and ResNet34 V2 reports each record 10
    completed epochs.
3.  The baseline model was evaluated from an existing best checkpoint
    rather than retrained in the documented Phase 8 evaluation.
4.  The models differ in initialization and execution history: the
    baseline uses an existing checkpoint, Attention U-Net uses its
    recorded training run, and ResNet34 Attention U-Net V2 uses an
    ImageNet-pretrained ResNet34 encoder.
5.  The augmentation configuration documents intended transformations.
    The configuration audit itself did not load images or masks and did
    not apply augmentation.
6.  These experiments do not establish clinical diagnostic performance
    or readiness for clinical deployment.
7.  Additional metrics, statistical claims, explainability findings, and
    uncertainty results should be included only when supported by their
    corresponding verified reports and analysis files.

## 10. Chapter Summary

This methodology describes the dataset configuration, preprocessing and
mask handling, documented augmentation policy, segmentation models,
configured training protocol, and available execution evidence. It
distinguishes configured settings from completed experiments and states
the limitations relevant to interpreting validation results.

------------------------------------------------------------------------

**Reproducibility note:** This document is based on the supplied
consolidated methodology evidence and evidence-bundle audit report. It
excludes personal information and local or private storage paths.
Unsupported execution details and results have not been added.
