# Phase 11 — Step 26.3: Error Analysis

## 1. Objective
This analysis investigates pixel-level segmentation errors, image-wise failure cases, common difficult images, and false-positive versus false-negative dominant behaviour across three segmentation models.

## 2. Experimental Configuration
- Dataset: ISIC 2018 Task 1
- Validation images: 100
- Models: Baseline U-Net, Attention U-Net, ResNet34 Attention U-Net V2
- Prediction threshold: 0.5
- Training performed during analysis: No
- Checkpoints modified: No

## 3. Model-wise Pixel-level Results
| Model                       |     FP |      FN |   Global_Dice |   Global_IoU |   Pixel_error_rate |
|:----------------------------|-------:|--------:|--------------:|-------------:|-------------------:|
| Baseline U-Net              | 707773 | 1157706 |      0.813411 |     0.685503 |          0.0711624 |
| Attention U-Net             | 803470 | 1027423 |      0.820918 |     0.696235 |          0.069843  |
| ResNet34 Attention U-Net V2 | 850178 |  336672 |      0.891723 |     0.804603 |          0.0452747 |

## 4. Failure Pattern Distribution
| Model                       |   FP-dominant |   FN-dominant |   Balanced |   FP-dominant_Percent |   FN-dominant_Percent |
|:----------------------------|--------------:|--------------:|-----------:|----------------------:|----------------------:|
| Attention U-Net             |            72 |            28 |          0 |                    72 |                    28 |
| Baseline U-Net              |            70 |            30 |          0 |                    70 |                    30 |
| ResNet34 Attention U-Net V2 |            82 |            18 |          0 |                    82 |                    18 |

## 5. Error Contribution
| Model                       |   Mean_FP |   Mean_FN |   Mean_FP_Contribution |   Mean_FN_Contribution |   Mean_Error_Pixels |
|:----------------------------|----------:|----------:|-----------------------:|-----------------------:|--------------------:|
| Attention U-Net             |   8034.7  |  10274.2  |               0.680058 |               0.319942 |             18308.9 |
| Baseline U-Net              |   7077.73 |  11577.1  |               0.669652 |               0.330348 |             18654.8 |
| ResNet34 Attention U-Net V2 |   8501.78 |   3366.72 |               0.796172 |               0.203828 |             11868.5 |

## 6. Common Difficult Images
| Image_ID     |
|:-------------|
| ISIC_0012346 |
| ISIC_0020999 |
| ISIC_0021714 |
| ISIC_0021914 |

| Image_ID     |   Mean_Dice |   Minimum_Dice |   Maximum_Dice |   Total_FP |   Total_FN |
|:-------------|------------:|---------------:|---------------:|-----------:|-----------:|
| ISIC_0012346 |    0.129307 |       0        |       0.38792  |      26354 |      16757 |
| ISIC_0020999 |    0.498657 |       0.412766 |       0.595686 |      34490 |      23665 |
| ISIC_0021714 |    0.574624 |       0.453716 |       0.777019 |       2466 |     272793 |
| ISIC_0021914 |    0.547219 |       0.399712 |       0.737711 |      72683 |      80259 |

## 7. Major Findings
- Highest pooled global Dice was observed for ResNet34 Attention U-Net V2.
- Lowest pooled pixel error rate was observed for ResNet34 Attention U-Net V2.
- 63 validation images were FP-dominant across all three models.
- 13 validation images were FN-dominant across all three models.
- ResNet34 Attention U-Net V2 had the highest count of FP-dominant images among the three models.
- ResNet34 V2 achieved the strongest aggregate segmentation results, but retained false-positive errors and difficult image-specific failures.
- Common difficult images demonstrate that aggregate metrics alone do not describe every image-level failure.

## 8. Interpretation and Limitations
Failure classification was based on whether the number of false-positive pixels exceeded false-negative pixels. This is a descriptive numerical classification, not a clinical definition of over-segmentation or under-segmentation.
The four common difficult images were identified using the intersection of each model's bottom 10 percent of image-wise Dice scores. This is a dataset-specific descriptive definition.
The analysis does not establish the clinical or biological causes of segmentation failures.
Global pooled Dice and image-wise mean Dice are different aggregation measures and should not be interpreted as identical.

## 9. Conclusion
The ResNet34 Attention U-Net V2 showed the strongest overall pixel-level segmentation performance among the evaluated models. Nevertheless, all models demonstrated image-specific failure patterns. False-positive dominant behaviour was more frequent than false-negative dominant behaviour in this validation set. The common difficult images provide specific cases for further investigation.

## 10. Reproducibility
This report was generated from previously saved Phase 8, Phase 10, and Phase 11 analysis artifacts. No model training, optimizer update, or checkpoint modification was performed.