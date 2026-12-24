# Step 26.4.4 — Final Prediction Behaviour Analysis

Generated: 2026-11-18T14:33:32.159682

## 1. Objective

To consolidate confidence analysis, probability calibration, and integrated prediction behaviour for the three segmentation models.

## 2. Model-wise Results

| Model | Brier Score | Binary NLL | ECE | Mean Image ECE |
|---|---:|---:|---:|---:|
| Baseline U-Net | 0.057791 | 0.218507 | 0.040962 | 0.063370 |
| Attention U-Net | 0.056174 | 0.215546 | 0.038031 | 0.062091 |
| ResNet34 Attention U-Net V2 | 0.034355 | 0.122436 | 0.024088 | 0.044053 |

## 3. Confidence Findings

- Baseline U-Net and Attention U-Net have higher mean confidence on false negatives than false positives.
- ResNet34 Attention U-Net V2 has lower mean false-negative confidence than the other two models.
- ResNet34 Attention U-Net V2 has the highest high-confidence false-positive fraction.

## 4. Calibration Findings

- ResNet34 Attention U-Net V2 has the lowest Brier Score.
- ResNet34 Attention U-Net V2 has the lowest Binary Negative Log-Likelihood.
- ResNet34 Attention U-Net V2 has the lowest pooled pixel-level Expected Calibration Error.
- Attention U-Net has slightly lower calibration errors than Baseline U-Net.

## 5. Overall Interpretation

- ResNet34 Attention U-Net V2 demonstrates the strongest calibration results among the three evaluated models on this validation dataset.
- Lower calibration metrics do not imply that every individual prediction is correct.
- High-confidence false positives remain an important error pattern for ResNet34 Attention U-Net V2.

## 6. Limitations

- Confidence is defined using the predicted-class probability.
- ECE depends on the selected number and boundaries of bins.
- Pixel-level observations are spatially correlated.
- Validation-set calibration does not establish external or clinical calibration.
- The analysis does not establish causal explanations for model errors.

## 7. Reproducibility and Integrity

- Three previous source reports were loaded and verified.
- No model training was performed.
- No model checkpoint was modified.
- Analysis used previously generated confidence and calibration evidence.

## 8. Conclusion

ResNet34 Attention U-Net V2 achieved the lowest Brier Score, Binary NLL, and pooled pixel-level ECE among the evaluated models. However, high-confidence false positives remain relevant, and external calibration is not established by this validation analysis.
