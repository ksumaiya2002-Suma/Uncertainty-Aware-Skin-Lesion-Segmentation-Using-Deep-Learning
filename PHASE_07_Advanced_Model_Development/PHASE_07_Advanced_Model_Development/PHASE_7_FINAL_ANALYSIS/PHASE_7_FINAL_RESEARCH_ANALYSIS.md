
# PHASE 7 — FINAL RESEARCH ANALYSIS

## Project
Uncertainty-Aware Skin-Lesion Segmentation Using Deep Learning

## Dataset
ISIC 2018 Task 1

## Framework
PyTorch

## Phase 7 Objective
Advanced model architecture development, integration,
technical verification and architecture documentation.

---

## 1. Models Developed

### 1.1 Baseline U-Net
- Parameters: 7,763,041
- Encoder-decoder architecture.
- Four encoder and four decoder stages.
- Direct skip connections.
- Baseline training was completed previously in Phase 6.

### 1.2 Attention U-Net
- Parameters: 7,851,533
- Four Attention Gates.
- Attention refinement before skip-feature concatenation.
- Output consists of raw segmentation logits.
- Additional parameters over baseline: 88,492
- Relative parameter increase: 1.1399%.

### 1.3 ResNet34 Attention U-Net V2
- Parameters: 24,701,389
- ResNet34 encoder.
- Four Attention Gates.
- Decoder with segmentation output layer.
- Official ImageNet V1 pretrained encoder weights loaded.
- Pretrained encoder tensors verified: 180/180.
- ImageNet classifier head excluded from segmentation model.
- Decoder and Attention Gate components remain independently initialized.

---

## 2. Architecture Comparison

| Model | Parameters |
|---|---:|
| Baseline U-Net | 7,763,041 |
| Attention U-Net | 7,851,533 |
| ResNet34 Attention U-Net V2 | 24,701,389 |

Attention U-Net adds 88,492 parameters over baseline,
equivalent to 1.1399% increase.

ResNet34 Attention U-Net V2 contains 16,938,348
additional parameters over baseline.

Parameter count is an architectural measure.
It does not establish segmentation accuracy or superiority.

---

## 3. Pretrained Encoder Verification

- Official ResNet34 ImageNet V1 weights downloaded.
- Weight file size: 83.275 MB.
- Checkpoint entries: 182.
- Encoder tensors selected: 180.
- Classifier tensors excluded: 2.
- Compatible encoder tensors: 180.
- Exact tensor equality verification: PASS.
- Missing encoder keys: 0.
- Shape mismatches: 0.

---

## 4. Full-Resolution Forward Verification

- Device: CPU.
- Input shape: (1, 3, 512, 512).
- Output shape: (1, 1, 512, 512).
- Forward latency: 4.6463 seconds.
- Output finite: True.
- Output format: Raw segmentation logits.

### Attention maps

| Gate | Minimum | Maximum |
|---|---:|---:|
| AG1 | 0.414416 | 0.558038 |
| AG2 | 0.445696 | 0.632875 |
| AG3 | 0.419399 | 0.528013 |
| AG4 | 0.501942 | 0.593111 |

All four attention maps were finite and within the [0,1] range.

These measurements do not demonstrate learned attention effectiveness,
because no segmentation training was performed in Phase 7.

---

## 5. Source Integrity

All four protected sources were verified against their recorded SHA256 hashes:

- baseline_unet.py
- attention_unet.py
- attention_gate.py
- resnet34_attention_unet_v2.py

No protected source modification was detected.

No baseline checkpoint modification was performed.

---

## 6. Phase 7 Limitations

The following experiments were not performed in Phase 7:

- Attention U-Net training.
- ResNet34 Attention U-Net V2 training.
- Comparative Dice and IoU evaluation.
- Comparative validation loss evaluation.
- Generalization analysis.
- Uncertainty quantification.
- Statistical significance testing.
- Explainability experiments.

These are not Phase 7 conclusions and must not be inferred from architecture tests.

---

## 7. Research Conclusion

Phase 7 established three model architectures and verified
their relevant technical components.

The Attention U-Net integration and ResNet34 pretrained encoder
loading were verified.

The ResNet34 Attention U-Net V2 successfully completed a
512x512 synthetic CPU forward pass with finite segmentation logits
and four valid attention maps.

The project is technically prepared to proceed to the controlled
training and model-comparison experiments planned in Phase 8.

No claim of advanced-model performance superiority is made.

---

## 8. Experiment Boundary

- No Phase 7 advanced-model training performed.
- No optimizer step performed.
- No GPU used in the final analysis.
- No baseline checkpoint modified.
- Phase 8 has not started.
