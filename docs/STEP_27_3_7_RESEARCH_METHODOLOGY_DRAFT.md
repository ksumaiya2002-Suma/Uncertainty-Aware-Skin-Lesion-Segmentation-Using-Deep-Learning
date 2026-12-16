# Chapter 3: Research Methodology

## 3.1 Research Design

This study investigates deep-learning-based skin-lesion segmentation through a comparative experimental framework. Three segmentation architectures were considered: a baseline U-Net, an Attention U-Net, and a ResNet34 Attention U-Net V2.

The experimental workflow included dataset preparation, image preprocessing, training augmentation, model development, controlled training, checkpoint-based evaluation, and quantitative comparison. The methodology and reported experimental settings are based on the project's verified configuration files and execution reports.

## 3.2 Dataset

The experiments used the ISIC 2018 Task 1 dataset.

The verified experimental split contained:

| Dataset component | Number of images |
|---|---:|
| Training set | 2594 |
| Validation set | 100 |

All model inputs were configured at a spatial resolution of 512 × 512 pixels. The input images contained 3 RGB channels, while the corresponding segmentation masks contained 1 channel.

The validation set was used for model validation and checkpoint-related evaluation. It should not be interpreted as an independent test set.

## 3.3 Image Preprocessing

The selected preprocessing strategy was Dataset-Specific RGB Standardization.

Images were represented as RGB PNG uint8 and resized while preserving their aspect ratio. The target spatial resolution was 512 × 512 pixels.

The preprocessing configuration specified:

- Aspect-ratio-preserving image resizing.
- Reflection padding for images.
- Nearest-neighbour interpolation for segmentation masks.
- Constant zero padding for masks.
- Background mask value: 0.
- Lesion mask value: 255.

### 3.3.1 RGB Standardization

Dataset-specific channel-wise standardization was applied during PyTorch dataset loading.

The channel means were:

- Red: 0.710491
- Green: 0.547116
- Blue: 0.502974

The channel standard deviations were:

- Red: 0.170804
- Green: 0.171182
- Blue: 0.186535

The transformation was:

X_norm = (X / 255 - mean) / std

The operation was applied channel-wise to the RGB image.

## 3.4 Data Augmentation

The project's augmentation configuration used Albumentations version 2.0.8.

### 3.4.1 Geometric Augmentation

The configured geometric transformations were:

- HorizontalFlip (probability: 0.5)
- VerticalFlip (probability: 0.5)
- RandomRotate90 (probability: 0.5)
- Rotate (probability: 0.3); rotation range: [-15, 15] degrees

Geometric transformations were synchronized between the input image and its corresponding segmentation mask. Nearest-neighbour interpolation was specified for mask transformations.

### 3.4.2 Photometric Augmentation

The configured photometric transformations were:

- RandomBrightnessContrast (probability: 0.3)
- HueSaturationValue (probability: 0.2)
- GaussNoise (probability: 0.15)
- GaussianBlur (probability: 0.1)

Photometric transformations were applied to images and not to segmentation masks.

### 3.4.3 Training and Validation Policy

Random augmentation was enabled for training data. The configuration specified no random augmentation for validation or test data.

These are configured augmentation policies; their presence in the configuration does not independently establish the frequency of each transformation in the completed training run.

## 3.5 Segmentation Architectures

Three model configurations were included in the comparative study.

### 3.5.1 Baseline U-Net

The baseline model used an encoder-decoder U-Net architecture. Its implementation included convolutional blocks, downsampling operations, a bottleneck, upsampling operations, decoder blocks, and a final convolutional output layer.

The model generated segmentation logits. The existing best checkpoint from the earlier baseline training phase was retained for the Phase 8 evaluation.

### 3.5.2 Attention U-Net

The Attention U-Net extended the U-Net architecture with attention gates at four decoder skip-connection levels.

The attention gates weighted encoder features before their integration into the decoder. The implementation supported returning attention coefficients for inspection.

The model was freshly initialized and trained during the controlled Phase 8 experiment.

### 3.5.3 ResNet34 Attention U-Net V2

The third architecture used a ResNet34 encoder integrated with an attention-based U-Net decoder.

The encoder was initialized using official ImageNet-pretrained ResNet34 weights. The decoder and attention components were freshly initialized for the segmentation experiment.

The implementation included four attention-gate levels and produced a full-resolution segmentation output.

## 3.6 Training Configuration

The shared training configuration specified:

| Parameter | Configured value |
|---|---|
| Batch size | 4 |
| Maximum configured epochs | 30 |
| Random seed | 42 |
| Optimizer | AdamW |
| Learning rate | 0.0001 |
| Weight decay | 0.0001 |
| Gradient clipping norm | 1.0 |
| Mixed precision | False |
| Validation threshold | 0.5 |

### 3.6.1 Loss Function

The configured segmentation objective combined binary cross-entropy with logits and Soft Dice loss.

Total loss = (BCE weight × BCE loss) + (Soft Dice weight × Soft Dice loss)

The two loss components were assigned equal weights in the verified execution configuration.

### 3.6.2 Optimizer and Learning-Rate Scheduler

The optimizer was AdamW with a learning rate of 0.0001 and weight decay of 0.0001.

The learning-rate scheduler was ReduceLROnPlateau, configured in minimization mode. Its factor was 0.5, patience was 3, and minimum learning rate was 1e-07.

Early stopping was configured with patience 8 and minimum improvement delta 0.0001.

## 3.7 Actual Model Execution

The configured maximum epoch count must be distinguished from the actual training duration documented in the execution reports.

| Model | Actual execution | Best checkpoint information |
|---|---|---|
| Baseline U-Net | Existing checkpoint evaluated; no new Phase 8 training | Epoch 7 |
| Attention U-Net | 10 completed epochs | Best validation loss: 0.210309 |
| ResNet34 Attention U-Net V2 | 10 completed epochs | Best epoch: 8 |

The Attention U-Net training report recorded a Tesla T4 GPU and a total training time of 2922.87 seconds.

The ResNet34 Attention U-Net V2 training report recorded completion of 10 epochs, with its best validation checkpoint at epoch 8.

The baseline model was evaluated using its pre-existing best checkpoint. Its Phase 8 evaluation used 100 validation images and a threshold of 0.5.

The actual controlled training duration for the two newly trained models was ten epochs each, despite the shared configuration specifying a maximum of thirty epochs. The baseline model was not retrained in this experiment.

## 3.8 Evaluation Protocol

The model evaluation used a validation threshold of 0.5.

The execution configuration listed the following evaluation metrics:

- Validation loss
- Dice score
- Intersection over Union (IoU)
- Precision
- Recall
- F1 score

The evaluation reports and subsequent comparative analyses are documented separately in the Results chapter. Metric aggregation procedures must be stated alongside the corresponding results to distinguish per-image averages from pooled pixel-level metrics.

## 3.9 Reproducibility and Experimental Integrity

The verified configuration specified random seed 42. Source files, model checkpoints, dataset manifests, and configuration files were maintained as separate project artifacts.

The baseline checkpoint was not overwritten during Phase 8. The ResNet34 encoder initialization used the verified pretrained-weight loading procedure.

The methodology documentation distinguishes between configured experimental settings and actual execution records. Reported epoch counts and checkpoint selections are based on the training reports rather than the maximum epoch value in the shared configuration.

## 3.10 Methodological Scope and Limitations

The reported experiments used the verified training and validation split described above. The validation set therefore provides evidence about performance on the project's validation images, not an independent external clinical test.

The configured augmentation policy describes the intended transformations and probabilities. It should not be interpreted as proof that every transformation was applied to every image.

The three models also differed in initialization: the baseline used an existing checkpoint, the Attention U-Net used fresh initialization, and the ResNet34 Attention U-Net V2 used an ImageNet-pretrained encoder with freshly initialized segmentation components.

These differences should be considered when interpreting the comparative results.

## 3.11 Chapter Summary

This chapter described the dataset, preprocessing strategy, augmentation policy, segmentation architectures, training configuration, actual model execution, and validation protocol used in the project. The subsequent chapter presents the quantitative results, statistical comparisons, uncertainty analysis, and explainability findings.
