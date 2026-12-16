# DERMA-AI: Uncertainty-Aware Skin-Lesion Segmentation Using Deep Learning

An academic deep-learning research project focused on skin-lesion segmentation, model comparison, uncertainty quantification, and explainable AI using the ISIC 2018 dataset.

## Project Overview

DERMA-AI investigates deep-learning approaches for segmenting skin lesions in dermoscopic images. It compares multiple segmentation architectures and explores uncertainty-aware evaluation to better understand prediction reliability and segmentation errors.

**Research focus:** Medical Image Segmentation, Deep Learning, Uncertainty Estimation, Model Evaluation, and Explainable AI.

## Research Objectives

- Develop and evaluate deep-learning-based skin-lesion segmentation models.
- Compare Baseline U-Net, Attention U-Net, and ResNet34 Attention U-Net V2.
- Analyse segmentation performance using quantitative evaluation metrics.
- Investigate predictive uncertainty using Test-Time Augmentation and entropy-based analysis.
- Study calibration, confidence, and segmentation error behaviour.
- Organise research outputs for reproducibility and further analysis.

## Dataset

**Dataset:** ISIC 2018 – Task 1: Lesion Boundary Segmentation.

The project uses dermoscopic images and corresponding segmentation masks.

**Dataset source:** [ISIC Archive](https://www.isic-archive.com/)

The original dataset is not included in this repository. Users should obtain it from the official source and follow its applicable terms of use.

## Model Architectures

| Model | Description |
|---|---|
| Baseline U-Net | Convolutional encoder-decoder architecture |
| Attention U-Net | U-Net with attention gates |
| ResNet34 Attention U-Net V2 | ResNet34-based encoder with attention-guided segmentation decoder |

## Methodology

1. Dataset preparation and preprocessing
2. Image augmentation and data loading
3. Model architecture development
4. Model training and validation
5. Quantitative performance evaluation
6. Statistical comparison
7. Uncertainty estimation
8. Calibration and error analysis
9. Explainability and visual analysis

## Evaluation and Research Analysis

The project investigates the following evaluation and analysis methods:

- Dice Similarity Coefficient (Dice)
- Intersection over Union (IoU)
- Precision and Recall
- Boundary-based metrics
- Confidence intervals
- Statistical significance analysis
- Brier Score
- Negative Log-Likelihood (NLL)
- Expected Calibration Error (ECE)
- Test-Time Augmentation (TTA)
- Predictive entropy and variance-based uncertainty
- Uncertainty-based error detection

Detailed research outputs are organised in the repository's results directory and research analytics workbook.

## Repository Structure

```text
DERMA-AI/
│
├── assets/
├── docs/
├── notebooks/
│   └── DERMA_AI_Research_Notebook_FINAL.ipynb
├── results/
├── src/
│   ├── baseline_unet.py
│   ├── attention_gate.py
│   ├── attention_unet.py
│   ├── resnet34_attention_unet.py
│   ├── resnet34_attention_unet_v2.py
│   ├── segmentation_losses.py
│   ├── training_engine.py
│   └── ...
├── streamlit_app/
├── tableau/
├── DERMA_AI_RESEARCH_ANALYTICS.xlsx
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/ksumaiya2002-Suma/Uncertainty-Aware-Skin-Lesion-Segmentation-Using-Deep-Learning.git
cd Uncertainty-Aware-Skin-Lesion-Segmentation-Using-Deep-Learning
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Research Notebook

The `notebooks/` directory contains the final research notebook documenting the project workflow, model development, evaluation, and analysis.

The notebook can be opened using Google Colab or Jupyter Notebook.

## Research Analytics

The Excel workbook `DERMA_AI_RESEARCH_ANALYTICS.xlsx` contains organised research metrics, statistical analysis, calibration results, uncertainty analysis, and training-history data.

## Project Development

The repository currently includes the final research notebook, Python source modules, dependency information, and research analytics workbook.

Additional research documentation, segmentation visualisations, Tableau dashboards, and the Streamlit interactive demonstration are part of the ongoing portfolio development.

## Limitations

This project is a research and educational implementation. Its results should not be interpreted as clinical validation or used as a substitute for professional medical diagnosis.

The reported validation performance does not establish generalisation to independent external clinical datasets.

## Future Scope

- Interactive skin-lesion segmentation demonstration
- Advanced uncertainty visualisation
- Explainability and attention-map analysis
- Interactive Tableau research dashboards
- Streamlit-based model demonstration
- Further evaluation on independent datasets

## Author

**Sumaiya Khatun**

**Research Project:** DERMA-AI

**Domain:** Deep Learning | Medical Image Segmentation | Uncertainty Quantification | Explainable AI

---

*This repository documents an academic research project and its associated implementation and analysis materials.*
