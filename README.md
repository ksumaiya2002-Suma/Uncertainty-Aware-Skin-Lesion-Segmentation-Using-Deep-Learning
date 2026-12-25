# DERMA-AI: Uncertainty-Aware Skin-Lesion Segmentation Using Deep Learning

**An Academic Deep Learning Research Project | Medical Image Segmentation | Uncertainty Quantification | Explainable AI**

DERMA-AI is an academic deep-learning research project focused on skin-lesion segmentation using dermoscopic images. The project investigates deep-learning architectures, segmentation performance, predictive uncertainty, statistical evaluation, and explainability using the **ISIC 2018 – Task 1: Lesion Boundary Segmentation** dataset.

---

## Project Overview

DERMA-AI explores the development and evaluation of deep-learning models for segmenting skin lesions in dermoscopic images.

The research follows a structured, multi-phase workflow, covering dataset verification, exploratory data analysis, image preprocessing, model development, training, uncertainty quantification, comprehensive evaluation, statistical analysis, and explainability.

The project compares multiple segmentation architectures and organises the research outputs into reproducible documentation, Python source modules, notebooks, analytical results, and interactive dashboards.

## Project Objectives

- Develop deep-learning models for skin-lesion segmentation.
- Implement and compare baseline and attention-based segmentation architectures.
- Investigate ResNet34-based encoder architectures.
- Evaluate segmentation performance using quantitative and boundary-based metrics.
- Analyse model prediction behaviour and segmentation errors.
- Estimate predictive uncertainty using entropy-based analysis and Test-Time Augmentation (TTA).
- Investigate confidence, calibration-related behaviour, and uncertainty-based error detection.
- Explore explainability through Grad-CAM and attention visualisations.
- Organise research outputs for reproducibility and further analysis.

## Model Architectures

| Model | Description |
|---|---|
| Baseline U-Net | Encoder-decoder architecture for image segmentation |
| Attention U-Net | U-Net enhanced with attention gates |
| ResNet34 Attention U-Net V2 | ResNet34-based encoder with attention-guided segmentation |

The project investigates these architectures through model development, training, validation, comparative evaluation, and research analysis.

## Research Workflow

The project is organised into 12 sequential research phases.

1. Environment setup and dataset verification
2. Exploratory data analysis
3. Statistical analysis and feature engineering
4. Image preprocessing
5. Dataset preparation and augmentation
6. Baseline U-Net development and combined loss implementation
7. Advanced model development
8. Training and model comparison
9. Uncertainty quantification and interactive analysis
10. Comprehensive model evaluation
11. Statistical analysis and explainability
12. Project consolidation and compact documentation with live dashboard links

## Evaluation and Research Analysis

The project investigates several segmentation and research evaluation methods:

- Dice Similarity Coefficient (Dice)
- Intersection over Union (IoU)
- Precision and Recall
- Boundary-based evaluation
- Threshold sensitivity analysis
- Lesion-size-based performance analysis
- Bootstrap confidence intervals
- Statistical comparisons
- Predictive entropy
- Test-Time Augmentation (TTA) variance
- Uncertainty-based error detection
- Calibration-related analysis
- Grad-CAM and attention-based visual analysis

Reported results should be interpreted within the scope of the project's validation setup and documented methodology.

## Interactive Research Dashboard Gallery

The project includes interactive HTML dashboards developed across five major research phases.

| Phase | Research Focus | Dashboard |
|---|---|---|
| Phase 06 | Baseline U-Net Development | [Open Dashboard](https://ksumaiya2002-suma.github.io/Uncertainty-Aware-Skin-Lesion-Segmentation-Using-Deep-Learning/PHASE_06_Baseline_UNet_Development_and_Combined_Loss_Implementation/PHASE_06_Dashboard_and_Research_Analytics/PHASE_6_INTERACTIVE_RESEARCH_DASHBOARD.html) |
| Phase 08 | Training and Model Comparison | [Open Dashboard](https://ksumaiya2002-suma.github.io/Uncertainty-Aware-Skin-Lesion-Segmentation-Using-Deep-Learning/PHASE_08_Training_and_Model_Comparison/PHASE_08_Training_and_Model_Comparison/PHASE_8_FINAL_DASHBOARD/PHASE_8_COMPLETE_INTERACTIVE_DASHBOARD.html) |
| Phase 09 | Uncertainty Quantification | [Open Dashboard](https://ksumaiya2002-suma.github.io/Uncertainty-Aware-Skin-Lesion-Segmentation-Using-Deep-Learning/PHASE_09_Uncertainty_Quantification_Analysis_and_Interactive_Dashboard/PHASE_09_Uncertainty_Quantification_Analysis_and_Interactive_Dashboard/dashboard/PHASE_9_FINAL_INTERACTIVE_DASHBOARD.html) |
| Phase 10 | Comprehensive Model Evaluation | [Open Dashboard](https://ksumaiya2002-suma.github.io/Uncertainty-Aware-Skin-Lesion-Segmentation-Using-Deep-Learning/PHASE_10_Comprehensive_Model_Evaluation/PHASE_10_7_Final_Documentation/PHASE_10_FINAL_DASHBOARD.html) |
| Phase 11 | Statistical Analysis and Explainability | [Open Dashboard](https://ksumaiya2002-suma.github.io/Uncertainty-Aware-Skin-Lesion-Segmentation-Using-Deep-Learning/PHASE_11_Statistical_Analysis_and_Explainability/dashboard/PHASE_11_FINAL_DASHBOARD_OPTIMIZED.html) |

**Explore the complete dashboard collection:** [Phase 12 – Interactive Dashboard Gallery](PHASE_12_Project_Consolidation_and_Compact_Documentation_with_Live_Dashboard_Links/Live_Dashboard_Links_and_Interactive_Gallery/README.md)

The Phase 12 gallery will provide an organised overview of the dashboards, their research focus, and their corresponding GitHub Pages links.

## Repository Structure

The repository is organised into 12 sequential research phases, supported by dedicated directories for implementation, documentation, notebooks, results, and interactive applications.

```text
DERMA-AI/
│
├── PHASE_01_Environment_and_Dataset_Verification/
│   └── Environment setup and dataset verification
│
├── PHASE_02_Exploratory_Data_Analysis/
│   └── Dataset exploration and exploratory analysis
│
├── PHASE_03_Statistical_Analysis_and_Feature_Engineering/
│   └── Statistical analysis and feature investigation
│
├── PHASE_04_Image_Preprocessing/
│   └── Image preprocessing workflow
│
├── PHASE_05_Dataset_Preparation_and_Augmentation/
│   └── Dataset preparation and augmentation
│
├── PHASE_06_Baseline_UNet_Development_and_Combined_Loss_Implementation/
│   └── Baseline U-Net, loss implementation and research dashboard
│
├── PHASE_07_Advanced_Model_Development/
│   └── Advanced segmentation model development
│
├── PHASE_08_Training_and_Model_Comparison/
│   └── Model training, comparison and statistical evaluation
│
├── PHASE_09_Uncertainty_Quantification_Analysis_and_Interactive_Dashboard/
│   └── Predictive uncertainty and interactive analysis
│
├── PHASE_10_Comprehensive_Model_Evaluation/
│   └── Segmentation, boundary and threshold evaluation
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
│   └── Research documentation and reports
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
│   └── Tableau dashboard resources
│
├── DERMA_AI_RESEARCH_ANALYTICS.xlsx
├── requirements.txt
└── README.md
```

### Research Phase Organisation

| Research Stage | Main Activities |
|---|---|
| Phases 01–05 | Environment, dataset verification, EDA, statistical analysis, preprocessing and augmentation |
| Phases 06–07 | Baseline U-Net implementation and advanced model development |
| Phase 08 | Controlled training and model comparison |
| Phase 09 | Uncertainty quantification and error analysis |
| Phase 10 | Comprehensive segmentation evaluation |
| Phase 11 | Statistical analysis and explainability |
| Phase 12 | Research consolidation and dashboard gallery |

### Supporting Project Directories

- **src/** – Python model architectures, attention modules, segmentation losses, and training components.
- **notebooks/** – Main research notebook documenting the project workflow.
- **results/** – Research outputs and evaluation materials.
- **docs/** – Research documentation and reports.
- **assets/** – Supporting project resources.
- **streamlit_app/** – Interactive application resources.
- **tableau/** – Tableau-related dashboard materials.
- **DERMA_AI_RESEARCH_ANALYTICS.xlsx** – Research analytics workbook.
- **requirements.txt** – Python dependencies.

## Technologies and Tools

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning Framework | PyTorch |
| Model Architectures | U-Net, Attention U-Net, ResNet34 |
| Computer Vision | Image Segmentation |
| Data Analysis | NumPy, Pandas, Scikit-learn |
| Visualisation | Matplotlib, Seaborn, Plotly |
| Research Environment | Google Colab, Jupyter Notebook |
| Web Technologies | HTML, CSS, JavaScript |
| Documentation | Markdown |
| Version Control | Git, GitHub |

## Research Notebook

The `notebooks/` directory contains the final research notebook documenting the project's workflow, model development, evaluation, and analysis.

The notebook can be explored using Google Colab or Jupyter Notebook.

## Research Analytics

The repository includes a research analytics workbook:

`DERMA_AI_RESEARCH_ANALYTICS.xlsx`

It organises research-related metrics, statistical analysis, calibration results, uncertainty analysis, and training-history information.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/ksumaiya2002-Suma/Uncertainty-Aware-Skin-Lesion-Segmentation-Using-Deep-Learning.git
```

### 2. Navigate to the project directory

```bash
cd Uncertainty-Aware-Skin-Lesion-Segmentation-Using-Deep-Learning
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Explore the research notebook

Open the notebook from the `notebooks/` directory using Google Colab or Jupyter Notebook.

**Dataset note:** The original ISIC dataset is not included in this repository. Obtain the dataset from the official ISIC source and follow its applicable terms of use.

## Key Skills Demonstrated

- Python Programming
- Deep Learning and PyTorch
- Computer Vision
- Medical Image Segmentation
- CNN-Based Model Architectures
- Model Development and Training
- Statistical Analysis
- Model Evaluation
- Uncertainty Quantification
- Explainable AI
- Data Visualisation
- Research Documentation
- Git and GitHub

## Limitations and Research Scope

- DERMA-AI is an academic research and educational project.
- The reported validation performance does not establish generalisation to independent external clinical datasets.
- The project has not undergone clinical validation.
- The models are not intended for medical diagnosis or clinical decision-making.
- Research findings should be interpreted in the context of the documented dataset, validation setup, and methodology.

## Future Scope

- Evaluation on independent external datasets.
- Further improvement of segmentation architectures.
- Advanced uncertainty calibration.
- More comprehensive explainability analysis.
- Interactive skin-lesion segmentation demonstration.
- Further development of the Streamlit application.
- Additional research visualisations and dashboards.

## Dataset

**ISIC 2018 – Task 1: Lesion Boundary Segmentation**

Official source: [ISIC Archive](https://challenge.isic-archive.com/)

The project uses dermoscopic images and their corresponding lesion segmentation masks.

## Project Information

**Project:** DERMA-AI  
**Domain:** Deep Learning | Medical Image Segmentation | Uncertainty Quantification | Explainable AI  
**Repository:** [GitHub Repository](https://github.com/ksumaiya2002-Suma/Uncertainty-Aware-Skin-Lesion-Segmentation-Using-Deep-Learning)  
**Live Portfolio:** [GitHub Pages](https://ksumaiya2002-suma.github.io/Uncertainty-Aware-Skin-Lesion-Segmentation-Using-Deep-Learning/)

---

*DERMA-AI is an academic research project documenting the development, evaluation, and analysis of deep-learning approaches for skin-lesion segmentation.*
