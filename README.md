# DERMA-AI: Uncertainty-Aware Skin-Lesion Segmentation Using Deep Learning

**An Academic Deep Learning Research Project | Medical Image Segmentation | Predictive Uncertainty | Statistical Evaluation | Explainable AI**

DERMA-AI is an academic deep-learning research project focused on automated skin-lesion segmentation using dermoscopic images. The project investigates deep-learning architectures, segmentation performance, predictive uncertainty, statistical evaluation, and explainability using the **ISIC 2018 – Task 1: Lesion Boundary Segmentation** dataset.

The research explores U-Net-based segmentation architectures, attention mechanisms, ResNet34-based encoders, uncertainty quantification, and comprehensive model evaluation through a structured 12-phase experimental workflow.

---

## Project Overview

Skin-lesion segmentation is an important computer vision task that involves identifying lesion regions from dermoscopic images.

DERMA-AI investigates deep-learning approaches for segmenting skin lesions and analysing the reliability and behaviour of model predictions.

The project brings together:

- Dataset verification and exploratory data analysis.
- Statistical investigation and image preprocessing.
- Deep-learning architecture development.
- Model training and comparative evaluation.
- Predictive uncertainty quantification.
- Segmentation error and boundary analysis.
- Statistical testing and explainable AI.
- Interactive research dashboards and technical documentation.

The complete research workflow is organised into 12 phases to maintain structured development, documentation, and reproducibility.

## Project Objectives

The primary objectives of DERMA-AI are:

1. Develop deep-learning models for skin-lesion segmentation.
2. Implement and investigate baseline and attention-based U-Net architectures.
3. Explore ResNet34-based encoder architectures for segmentation.
4. Compare model performance using quantitative segmentation metrics.
5. Investigate boundary quality and lesion-size-related performance.
6. Analyse prediction behaviour and segmentation errors.
7. Estimate predictive uncertainty using entropy-based methods and Test-Time Augmentation (TTA).
8. Investigate uncertainty-based error detection and calibration-related behaviour.
9. Explore model explainability through Grad-CAM and attention visualisations.
10. Organise experimental outputs into a structured and accessible research portfolio.

## Dataset

**ISIC 2018 – Task 1: Lesion Boundary Segmentation**

The project uses dermoscopic images and their corresponding lesion segmentation masks from the ISIC 2018 dataset.

Official dataset source: [ISIC Challenge Archive](https://challenge.isic-archive.com/)

The dataset is used for image exploration, preprocessing, model development, segmentation evaluation, and uncertainty analysis.

**Dataset availability:** Raw dataset files are not included in this repository. Users should obtain the dataset from its official source and follow the applicable terms of use.

## Model Architectures

Four segmentation architectures were developed and investigated during the DERMA-AI research workflow.

| Model Architecture | Description |
|---|---|
| Baseline U-Net | Encoder-decoder architecture used as the baseline segmentation model. |
| Attention U-Net | U-Net architecture incorporating attention gates for feature selection. |
| ResNet34 Attention U-Net | ResNet34-based encoder integrated with attention-guided segmentation components. |
| ResNet34 Attention U-Net V2 | An advanced ResNet34-based attention segmentation architecture developed during the model development phase. |

### Model Development Focus

The architecture development and comparison process investigates:

- Encoder-decoder structures.
- Feature extraction and representation.
- Skip connections.
- Attention mechanisms.
- Pretrained encoder integration.
- Segmentation loss functions.
- Model complexity and prediction behaviour.

Implementation files are organised in the `src/` directory.

## Research Workflow

The project follows a structured 12-phase research and development workflow.

| Phase | Research Stage | Main Focus |
|---|---|---|
| 01 | Environment and Dataset Verification | Environment setup and dataset integrity checks |
| 02 | Exploratory Data Analysis | Image inspection, dataset statistics and visual exploration |
| 03 | Statistical Analysis and Feature Engineering | Statistical investigation and feature analysis |
| 04 | Image Preprocessing | Image-mask alignment and preprocessing |
| 05 | Dataset Preparation and Augmentation | Dataset splitting, augmentation and data loading |
| 06 | Baseline U-Net Development | Baseline architecture and combined loss implementation |
| 07 | Advanced Model Development | Attention U-Net and ResNet34-based architecture development |
| 08 | Training and Model Comparison | Model training and comparative analysis |
| 09 | Uncertainty Quantification | Predictive uncertainty, entropy and TTA analysis |
| 10 | Comprehensive Model Evaluation | Pixel-wise, boundary and lesion-size evaluation |
| 11 | Statistical Analysis and Explainability | Statistical comparisons, error analysis and explainability |
| 12 | Project Consolidation | Documentation, research summaries and dashboard organisation |

## Evaluation and Research Analysis

DERMA-AI investigates multiple aspects of segmentation quality, model behaviour, and prediction reliability.

### Segmentation Evaluation

- Dice Similarity Coefficient (Dice).
- Intersection over Union (IoU).
- Precision and Recall.
- Pixel-wise evaluation.
- Boundary-based evaluation.
- Threshold sensitivity analysis.
- Lesion-size-based performance analysis.
- Qualitative prediction comparison.

### Uncertainty Quantification

- Predictive entropy.
- Test-Time Augmentation (TTA) variance.
- Uncertainty visualisation.
- Uncertainty-based error investigation.
- Calibration-related analysis.

### Statistical Analysis

- Statistical model comparisons.
- Bootstrap confidence intervals.
- Prediction behaviour analysis.
- Error distribution investigation.
- Comparative research analysis.

### Explainable AI

- Grad-CAM-based visual analysis.
- Attention mechanism visualisation.
- Prediction and segmentation error investigation.

The interpretation of research results should remain within the scope of the documented dataset, validation setup, and experimental methodology.

## Interactive Research Dashboard Gallery

DERMA-AI includes five interactive HTML research dashboards hosted through GitHub Pages.

These dashboards provide visual access to different stages of the research workflow, including model development, training, uncertainty quantification, evaluation, and explainability.

| Phase | Research Focus | Interactive Dashboard |
|---|---|---|
| Phase 06 | Baseline U-Net Development and Combined Loss | [Open Dashboard](https://ksumaiya2002-suma.github.io/Uncertainty-Aware-Skin-Lesion-Segmentation-Using-Deep-Learning/PHASE_06_Baseline_UNet_Development_and_Combined_Loss_Implementation/PHASE_06_Dashboard_and_Research_Analytics/PHASE_6_INTERACTIVE_RESEARCH_DASHBOARD.html) |
| Phase 08 | Training and Model Comparison | [Open Dashboard](https://ksumaiya2002-suma.github.io/Uncertainty-Aware-Skin-Lesion-Segmentation-Using-Deep-Learning/PHASE_08_Training_and_Model_Comparison/PHASE_08_Training_and_Model_Comparison/PHASE_8_FINAL_DASHBOARD/PHASE_8_COMPLETE_INTERACTIVE_DASHBOARD.html) |
| Phase 09 | Uncertainty Quantification Analysis | [Open Dashboard](https://ksumaiya2002-suma.github.io/Uncertainty-Aware-Skin-Lesion-Segmentation-Using-Deep-Learning/PHASE_09_Uncertainty_Quantification_Analysis_and_Interactive_Dashboard/PHASE_09_Uncertainty_Quantification_Analysis_and_Interactive_Dashboard/dashboard/PHASE_9_FINAL_INTERACTIVE_DASHBOARD.html) |
| Phase 10 | Comprehensive Model Evaluation | [Open Dashboard](https://ksumaiya2002-suma.github.io/Uncertainty-Aware-Skin-Lesion-Segmentation-Using-Deep-Learning/PHASE_10_Comprehensive_Model_Evaluation/PHASE_10_7_Final_Documentation/PHASE_10_FINAL_DASHBOARD.html) |
| Phase 11 | Statistical Analysis and Explainability | [Open Dashboard](https://ksumaiya2002-suma.github.io/Uncertainty-Aware-Skin-Lesion-Segmentation-Using-Deep-Learning/PHASE_11_Statistical_Analysis_and_Explainability/dashboard/PHASE_11_FINAL_DASHBOARD_OPTIMIZED.html) |

**Explore the complete dashboard collection:** [DERMA-AI Live Interactive Dashboard Gallery](PHASE_12_Project_Consolidation_and_Compact_Documentation_with_Live_Dashboard_Links/Live_Dashboard_Links_and_Interactive_Gallery/README.md)

The dashboard gallery also contains a centralised dashboard link document for convenient navigation.

## Repository Structure

The DERMA-AI repository is organised into 12 sequential research phases, supported by dedicated directories for source code, notebooks, documentation, research outputs, and interactive applications.

Each phase represents a specific stage of the research workflow, from initial dataset verification to final project consolidation.

### Repository Directory Tree

```text
DERMA-AI/
│
├── PHASE_01_Environment_and_Dataset_Verification/
│   └── Environment setup and dataset verification
│
├── PHASE_02_Exploratory_Data_Analysis/
│   └── Dataset exploration, image inspection and exploratory analysis
│
├── PHASE_03_Statistical_Analysis_and_Feature_Engineering/
│   └── Statistical analysis and feature engineering
│
├── PHASE_04_Image_Preprocessing/
│   └── Image preprocessing and image-mask alignment
│
├── PHASE_05_Dataset_Preparation_and_Augmentation/
│   └── Dataset splitting, augmentation and data loading
│
├── PHASE_06_Baseline_UNet_Development_and_Combined_Loss_Implementation/
│   └── Baseline U-Net, combined loss and research analytics
│
├── PHASE_07_Advanced_Model_Development/
│   └── Attention U-Net and ResNet34-based model development
│
├── PHASE_08_Training_and_Model_Comparison/
│   └── Model training, comparison and statistical analysis
│
├── PHASE_09_Uncertainty_Quantification_Analysis_and_Interactive_Dashboard/
│   └── Predictive uncertainty, entropy and TTA analysis
│
├── PHASE_10_Comprehensive_Model_Evaluation/
│   └── Pixel-wise, boundary, threshold and lesion-size evaluation
│
├── PHASE_11_Statistical_Analysis_and_Explainability/
│   └── Statistical analysis, error investigation and explainability
│
├── PHASE_12_Project_Consolidation_and_Compact_Documentation_with_Live_Dashboard_Links/
│   ├── Live_Dashboard_Links_and_Interactive_Gallery/
│   ├── Phase_Summaries/
│   ├── Model_Architecture_Summary/
│   ├── Results_and_Performance/
│   ├── Technologies_and_Tools/
│   └── Final_Portfolio_Summary/
│
├── assets/
│   └── Project assets and supporting visual resources
│
├── docs/
│   └── Technical documentation and research reports
│
├── notebooks/
│   └── DERMA_AI_Research_Notebook_FINAL.ipynb
│
├── results/
│   └── Research outputs and evaluation materials
│
├── src/
│   ├── baseline_unet.py
│   ├── attention_gate.py
│   ├── attention_unet.py
│   ├── resnet34_attention_unet.py
│   ├── resnet34_attention_unet_v2.py
│   ├── segmentation_losses.py
│   ├── training_engine.py
│   └── ...
│
├── streamlit_app/
│   └── Interactive application resources
│
├── tableau/
│   └── Tableau dashboard and visual analytics resources
│
├── DERMA_AI_RESEARCH_ANALYTICS.xlsx
├── requirements.txt
└── README.md
```

### Supporting Directories

- **`src/`** – Python model architectures, attention modules, segmentation losses and training components.
- **`notebooks/`** – Main research notebook documenting the experimental workflow.
- **`results/`** – Research outputs, evaluation results and visualisation resources.
- **`docs/`** – Technical documentation and research reports.
- **`assets/`** – Supporting project images and visual resources.
- **`streamlit_app/`** – Resources for the interactive Streamlit application.
- **`tableau/`** – Tableau dashboard and visual analytics materials.
- **`DERMA_AI_RESEARCH_ANALYTICS.xlsx`** – Consolidated research analytics workbook.
- **`requirements.txt`** – Python dependencies for the project environment.

The phase directories preserve the chronological research workflow, while the supporting directories organise implementation code, experimental materials, documentation, and portfolio resources.

## Technologies and Tools

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning Framework | PyTorch |
| Model Architectures | U-Net, Attention U-Net, ResNet34 |
| Data Analysis | NumPy, Pandas, Scikit-learn |
| Visualisation | Matplotlib, Seaborn, Plotly |
| Development Environment | Google Colab, Jupyter Notebook |
| Web Technologies | HTML, CSS, JavaScript |
| Version Control | Git, GitHub |
| Documentation | Markdown |

## Research Notebook

The `notebooks/` directory contains the final research notebook:

`DERMA_AI_Research_Notebook_FINAL.ipynb`

It documents the research workflow and provides a central notebook resource for exploring the project's experimental development and analysis.

The notebook can be opened using Google Colab or Jupyter Notebook.

## Research Analytics Workbook

The repository includes the following consolidated research analytics workbook:

`DERMA_AI_RESEARCH_ANALYTICS.xlsx`

The workbook supports the organisation and presentation of research-related analytics, model evaluation information, statistical analysis, uncertainty analysis, and experimental results.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/ksumaiya2002-Suma/Uncertainty-Aware-Skin-Lesion-Segmentation-Using-Deep-Learning.git
```

### 2. Navigate to the project directory

```bash
cd Uncertainty-Aware-Skin-Lesion-Segmentation-Using-Deep-Learning
```

### 3. Install the required dependencies

```bash
pip install -r requirements.txt
```

### 4. Open the research notebook

Navigate to the `notebooks/` directory and open the final notebook using Google Colab or Jupyter Notebook.

### 5. Obtain the dataset

Download the required ISIC 2018 dataset from the official [ISIC Challenge Archive](https://challenge.isic-archive.com/) and follow the applicable dataset terms of use.

**Note:** The raw dataset is not distributed through this repository. Dataset availability and access should be handled separately.

## Key Skills Demonstrated

This research project demonstrates practical experience and exploration in the following areas:

- Python Programming.
- Deep Learning and PyTorch.
- Computer Vision.
- Medical Image Segmentation.
- CNN-Based Architecture Development.
- U-Net and Attention Mechanisms.
- ResNet34-Based Model Development.
- Model Training and Evaluation.
- Statistical Analysis.
- Predictive Uncertainty Quantification.
- Explainable AI.
- Data Visualisation and Interactive Dashboards.
- Research Documentation.
- Git and GitHub.

## Limitations and Research Scope

- DERMA-AI is an academic research and educational project.
- The documented experimental results should be interpreted within the scope of the dataset and validation methodology used.
- Performance on independent external datasets has not been established by the documentation presented here.
- The project has not undergone clinical validation.
- The developed models are not intended for medical diagnosis or clinical decision-making.

## Future Scope

Potential directions for further development include:

- Evaluation using independent external datasets.
- Further improvement of segmentation architectures.
- Advanced uncertainty calibration and reliability analysis.
- More comprehensive explainability investigations.
- Additional segmentation error analysis.
- Further development of interactive application resources.
- Expansion of research visualisations and dashboards.

## Project Information

**Project Name:** DERMA-AI

**Full Title:** Uncertainty-Aware Skin-Lesion Segmentation Using Deep Learning

**Research Domain:** Deep Learning | Medical Image Segmentation | Uncertainty Quantification | Explainable AI

**Dataset:** ISIC 2018 – Task 1: Lesion Boundary Segmentation

**GitHub Repository:** [View DERMA-AI on GitHub](https://github.com/ksumaiya2002-Suma/Uncertainty-Aware-Skin-Lesion-Segmentation-Using-Deep-Learning)

**Live GitHub Pages:** [Explore DERMA-AI Portfolio](https://ksumaiya2002-suma.github.io/Uncertainty-Aware-Skin-Lesion-Segmentation-Using-Deep-Learning/)

---

*DERMA-AI is an academic research project documenting the development, evaluation, and analysis of deep-learning approaches for skin-lesion segmentation.*
