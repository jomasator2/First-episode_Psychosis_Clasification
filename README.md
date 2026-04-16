# First-Episode Psychosis Classification - Complete Workflow

Machine learning models for classification of First-Episode Psychosis (FEP) vs Healthy Controls using structural MRI radiomic features. This document describes the complete execution flow from data preprocessing to results visualization.

## Table of Contents

1. [Overview](#overview)
2. [Prerequisites](#prerequisites)
3. [Step 1: Radiomics Feature Extraction](#step-1-radiomics-feature-extraction)
4. [Step 2: Data Preprocessing](#step-2-data-preprocessing)
5. [Step 3: Classification and Model Training](#step-3-classification-and-model-training)
6. [Step 4: Results Visualization](#step-4-results-visualization)
7. [Step 5: Brain 3D Visualization](#step-5-brain-3d-visualization)
8. [Complete Pipeline Execution](#complete-pipeline-execution)

---

## Overview

The pipeline consists of five main steps:

1. **Radiomics Feature Extraction**: Extract radiomic features from MRI images using PyRadiomics
2. **Data Preprocessing**: Clean, normalize, and prepare features for machine learning
3. **Classification**: Train and evaluate machine learning models with explainability techniques
4. **Results Visualization**: Analyze and visualize model performance and interpretability
5. **Brain 3D Visualization**: Interactive 3D visualization of most discriminative brain regions

---

## Prerequisites

### System Requirements
- Python 3.11.9
- Conda or Miniconda
- Access to MRI data (FreeSurfer processed images)

### Directory Structure
```
First-episode_Psychosis_Clasification/
├── src/
│   ├── 1_radiomics/          # Feature extraction
│   ├── 2_preprocess_data/     # Data preprocessing
│   ├── 3_classification/      # Model training
│   ├── 4_results_viewer/      # Results visualization
│   └── 5_brain_visualization/ # 3D brain visualization
├── README.md
└── README_all.md
```

---

## Step 1: Radiomics Feature Extraction

This step extracts radiomic features from structural MRI images using PyRadiomics.

### 1.1 Setup Environment

Navigate to the radiomics directory:
```bash
cd src/1_radiomics
```

Create and activate the conda environment:
```bash
conda env create -f enviroment.yml
conda activate radiomics
```

### 1.2 Input Requirements

- **Input Directory**: FreeSurfer processed MRI images with segmentation masks
- **Configuration**: `Params.yaml` file with PyRadiomics parameters
- **Output**: CSV/TSV file with extracted radiomic features

### 1.3 Run Feature Extraction

#### Local Execution
```bash
./local_run_pyradiomics.sh
```

This script will:
1. Generate a CSV with subject IDs and mask paths from FreeSurfer data
2. Extract radiomic features for each subject and ROI
3. Save features to `../2_preprocess_data/data/df_processed_example.tsv`
4. Generate logs in `logs/logfile.txt`

#### HPC/SLURM Execution
```bash
sbatch run_radiomics.sh
```

### 1.4 Key Scripts

- **`generate_csv_freesurfer.py`**: Creates subject list from FreeSurfer directory
- **`calculate.py`**: Main feature extraction script using PyRadiomics
- **`Params.yaml`**: PyRadiomics configuration parameters

### 1.5 ROI Selection and Excluded Labels

Features are extracted from the FreeSurfer `aparc+aseg` parcellation using the **Desikan-Killiany atlas** for cortical regions and the standard FreeSurfer subcortical segmentation. The final feature matrix covers **107 ROIs**.

Although the `aparc+aseg` mask contains additional labels, the following **4 labels are explicitly excluded** from extraction (see `EXCLUDED_LABELS` in `calculate.py`):

| Label ID | FreeSurfer Structure | Reason for exclusion |
|---|---|---|
| 30 | `Left-vessel` | Vascular artifact; not a tissue region |
| 62 | `Right-vessel` | Vascular artifact; not a tissue region |
| 72 | `5th-Ventricle` | Inconsistently segmented; absent in most subjects |
| 80 | `non-WM-hypointensities` | Diffuse label without a discrete anatomical boundary |

These exclusions ensure that the radiomic feature matrix is aligned with the morphometric baseline (see Step 2.5) and with the ROI mapping in `src/4_results_viewer/data/freesurfer_mapping.csv`.

#### 107 ROIs used

**Cortical regions — left hemisphere** (34 ROIs, label IDs 1001–1035):

`ctx-lh-bankssts` · `ctx-lh-caudalanteriorcingulate` · `ctx-lh-caudalmiddlefrontal` · `ctx-lh-cuneus` · `ctx-lh-entorhinal` · `ctx-lh-fusiform` · `ctx-lh-inferiorparietal` · `ctx-lh-inferiortemporal` · `ctx-lh-isthmuscingulate` · `ctx-lh-lateraloccipital` · `ctx-lh-lateralorbitofrontal` · `ctx-lh-lingual` · `ctx-lh-medialorbitofrontal` · `ctx-lh-middletemporal` · `ctx-lh-parahippocampal` · `ctx-lh-paracentral` · `ctx-lh-parsopercularis` · `ctx-lh-parsorbitalis` · `ctx-lh-parstriangularis` · `ctx-lh-pericalcarine` · `ctx-lh-postcentral` · `ctx-lh-posteriorcingulate` · `ctx-lh-precentral` · `ctx-lh-precuneus` · `ctx-lh-rostralanteriorcingulate` · `ctx-lh-rostralmiddlefrontal` · `ctx-lh-superiorfrontal` · `ctx-lh-superiorparietal` · `ctx-lh-superiortemporal` · `ctx-lh-supramarginal` · `ctx-lh-frontalpole` · `ctx-lh-temporalpole` · `ctx-lh-transversetemporal` · `ctx-lh-insula`

**Cortical regions — right hemisphere** (34 ROIs, label IDs 2001–2035):

Mirror of left hemisphere (`ctx-rh-*`)

**Subcortical and other structures** (39 ROIs):

| Label ID | Structure | Label ID | Structure |
|---|---|---|---|
| 2 | Left-Cerebral-White-Matter | 41 | Right-Cerebral-White-Matter |
| 4 | Left-Lateral-Ventricle | 43 | Right-Lateral-Ventricle |
| 5 | Left-Inf-Lat-Vent | 44 | Right-Inf-Lat-Vent |
| 7 | Left-Cerebellum-White-Matter | 46 | Right-Cerebellum-White-Matter |
| 8 | Left-Cerebellum-Cortex | 47 | Right-Cerebellum-Cortex |
| 10 | Left-Thalamus-Proper | 49 | Right-Thalamus-Proper |
| 11 | Left-Caudate | 50 | Right-Caudate |
| 12 | Left-Putamen | 51 | Right-Putamen |
| 13 | Left-Pallidum | 52 | Right-Pallidum |
| 14 | 3rd-Ventricle | 53 | Right-Hippocampus |
| 15 | 4th-Ventricle | 54 | Right-Amygdala |
| 16 | Brain-Stem | 58 | Right-Accumbens-area |
| 17 | Left-Hippocampus | 60 | Right-VentralDC |
| 18 | Left-Amygdala | 63 | Right-choroid-plexus |
| 24 | CSF | 77 | WM-hypointensities |
| 26 | Left-Accumbens-area | 85 | Optic-Chiasm |
| 28 | Left-VentralDC | 251 | CC_Posterior |
| 31 | Left-choroid-plexus | 252 | CC_Mid_Posterior |
| — | — | 253 | CC_Central |
| — | — | 254 | CC_Mid_Anterior |
| — | — | 255 | CC_Anterior |

### 1.6 Output

The output TSV file contains:
- Subject identifiers
- ROI labels (107 ROIs, see Section 1.5)
- First-order statistics (mean, median, variance, etc.)
- Texture features (GLCM, GLRLM, GLSZM, etc.)
- Shape features (volume, surface area, sphericity, etc.)

---

## Step 2: Data Preprocessing

This step cleans and prepares the radiomic features for machine learning.

### 2.1 Setup Environment

Navigate to the preprocessing directory:
```bash
cd ../2_preprocess_data
```

Create and activate the conda environment:
```bash
conda env create -f environment.yml
conda activate jupyter_venv
```

### 2.2 Run Preprocessing

Open the Jupyter notebook:
```bash
jupyter notebook preprocess.ipynb
```

Or use JupyterLab:
```bash
jupyter lab preprocess.ipynb
```

### 2.3 Preprocessing Steps

The notebook performs:
1. **Data Loading**: Load radiomic features from Step 1, or use the original dataset from [Zenodo](https://zenodo.org/records/17285665) (automatically downloaded by `preprocess.ipynb`)
2. **Quality Control**: Remove features with missing values or low variance
3. **Feature Selection**: Select relevant features based on statistical tests
4. **Normalization**: Standardize or normalize feature values
5. **Data Splitting**: Create train/test splits
6. **Export**: Save processed data for classification

### 2.4 Output

Processed features are saved to:
- `data/features_outcome_df_processed_true.tsv`

This file is used as input for the classification step.

### 2.5 Morphometric Baseline Generation

To support a direct comparison between radiomic and conventional morphometric features (volumes, surface areas, cortical thickness), a separate feature matrix can be generated from FreeSurfer stats files using `generate_csv_volumetrics.py`.

This script reads `lh.aparc.stats`, `rh.aparc.stats`, and `aseg.stats` for each subject and extracts the following measures for the same 107 ROIs used in radiomic extraction:

| Source file | ROI type | Measures extracted |
|---|---|---|
| `lh.aparc.stats` | Cortical lh (34 ROIs) | `GrayVol_mm3`, `SurfArea_mm2`, `ThickAvg_mm` |
| `rh.aparc.stats` | Cortical rh (34 ROIs) | `GrayVol_mm3`, `SurfArea_mm2`, `ThickAvg_mm` |
| `aseg.stats` | Subcortical / other (39 ROIs) | `Volume_mm3` |

The 4 excluded labels (30, 62, 72, 80 — see Section 1.5) are not present in `freesurfer_mapping.csv` and are therefore not extracted by this script either, keeping both feature matrices consistent.

```bash
python generate_csv_volumetrics.py \
    --root   /path/to/freesurfer_subjects/ \
    --labels data/df_features.tsv \
    --output data/df_volumetrics.tsv \
    -v
```

Output: `data/df_volumetrics.tsv` — same format as `df_features.tsv` (columns `ID`, `Label`, `label{id}_<measure>`), ready to be used as input for the classification pipeline.

---

## Step 3: Classification and Model Training

This step trains machine learning models and evaluates their performance with explainability techniques.

### 3.1 Setup Environment

Navigate to the classification directory:
```bash
cd ../3_classification
```

Create and activate the conda environment:
```bash
conda env create -f environment.yml
conda activate pyclassification
```

### 3.2 Run Classification Pipeline

#### Local Execution
```bash
./local_run_train_and_evaluate.sh
```

This executes the complete classification pipeline with:
- Multiple ML algorithms (Random Forest, SVM, Logistic Regression, etc.)
- Cross-validation
- Hyperparameter tuning
- Model evaluation
- Explainability analysis (SHAP, LIME)

#### HPC/SLURM Execution
```bash
sbatch sbatch_run_train_and_evaluate.sh
```

### 3.3 Pipeline Components

The classification pipeline consists of three main scripts:

#### 3.3.1 Model Training and Evaluation (`1_train_and_evaluate.py`)
```bash
python 1_train_and_evaluate.py \
    --csv features_outcome_df_processed_true.tsv \
    --calculate_differences \
    --fine_tune_best_model \
    --results_base ../4_results_viewer/data \
    --ratios 40 \
    -v
```

**Parameters:**
- `--csv`: Input features file
- `--calculate_differences`: Compute statistical differences between groups
- `--fine_tune_best_model`: Perform hyperparameter optimization
- `--results_base`: Output directory for results
- `--ratios`: Train/test split ratio (e.g., 40 = 40% test)
- `-v`: Verbose output

**Output:**
- Model performance metrics (accuracy, precision, recall, F1-score, AUC)
- Cross-validation results
- Feature importance rankings
- Confusion matrices

#### 3.3.2 Model Comparison (`2_model_differences.py`)
Analyzes statistical differences between model performances.

#### 3.3.3 Best Model Retraining (`3_retrain_best_model_and_evaluate.py`)
Retrains the best performing model with optimized hyperparameters and generates:
- Final model predictions
- SHAP values for feature importance
- LIME explanations for individual predictions
- Calibration plots
- ROC curves

### 3.4 Supported Models

- Logistic Regression
- Support Vector Machine (SVM)
- Random Forest
- Gradient Boosting
- XGBoost
- Neural Networks

### 3.5 Explainability Techniques

- **SHAP (SHapley Additive exPlanations)**: Global and local feature importance
- **LIME (Local Interpretable Model-agnostic Explanations)**: Instance-level explanations
- **Feature Importance**: Model-specific feature rankings
- **Partial Dependence Plots**: Feature effect visualization

### 3.6 Output Files

Results are saved to `../4_results_viewer/data/`:
- `model_results.pkl`: Trained models and predictions
- `feature_importance.csv`: Feature importance scores
- `shap_values.pkl`: SHAP analysis results
- `performance_metrics.csv`: Model evaluation metrics
- `confusion_matrix.png`: Confusion matrix visualization

---

## Step 4: Results Visualization

This step provides interactive visualization and analysis of model results.

### 4.1 Setup Environment

Navigate to the results viewer directory:
```bash
cd ../4_results_viewer
```

Create and activate the conda environment:
```bash
conda env create -f enviroment.yml
conda activate jupyter_venv
```

### 4.2 View Results

Open the results notebook:
```bash
jupyter notebook results.ipynb
```

Or use JupyterLab:
```bash
jupyter lab results.ipynb
```

### 4.3 Visualization Components

The notebook includes:

1. **Performance Metrics**
   - Accuracy, precision, recall, F1-score
   - ROC curves and AUC scores
   - Precision-recall curves
   - Calibration plots

2. **Model Comparison**
   - Side-by-side model performance
   - Statistical significance tests
   - Cross-validation stability

3. **Feature Analysis**
   - Feature importance rankings
   - SHAP summary plots
   - SHAP dependence plots
   - Feature correlation heatmaps

4. **Explainability Visualizations**
   - SHAP waterfall plots for individual predictions
   - LIME explanations
   - Decision boundary visualizations
   - Feature contribution plots

5. **Clinical Interpretability**
   - Top discriminative features
   - ROI-specific analysis
   - Biomarker identification

### 4.4 Interactive Exploration

The notebook provides interactive widgets for:
- Selecting different models
- Filtering features by importance
- Exploring individual predictions
- Comparing feature effects across groups

---

## Step 5: Brain 3D Visualization

This step provides interactive 3D visualization of the most discriminative brain regions identified by the classification models.

### 5.1 Setup Environment

Navigate to the brain visualization directory:
```bash
cd ../5_brain_visualization
```

Activate the conda environment:
```bash
conda activate brain_visualization
```

### 5.2 Configuration

Edit the configuration paths in the run script (`run_3_1.py`):

```python
# Data paths
brain_path = "path/to/brain.nii"           # MRI brain volume
seg_path = "path/to/aparc+aseg.nii"        # FreeSurfer segmentation
lut_path = "../4_results_viewer/freesurfer_color_LUT"  # Color lookup table
json_path = "region_frequency_data.json"    # Region importance data

# Visualization parameters
N_REGIONS = 15  # Number of top regions to display
TITLE = "First-Episode Psychosis: Brain Regions Classification Model"
DESCRIPTION = "Description of your visualization..."
BRAIN_OPACITY = 0.08  # Brain surface transparency
```

### 5.3 Run Visualization

Execute the visualization script:
```bash
python run_3_1.py
```

### 5.4 Features

The 3D brain visualization provides:

1. **Interactive 3D Brain Model**
   - Rotate, zoom, and pan the brain
   - Auto-rotation toggle
   - Semi-transparent brain surface for anatomical context

2. **Region Highlighting**
   - Top N most discriminative regions colored by FreeSurfer LUT
   - Region labels and anatomical information
   - Frequency/importance metrics per region

3. **Context Information Panel**
   - Study title and description
   - Model information
   - Feature importance context

### 5.5 Input Requirements

- **Brain Volume**: FreeSurfer processed `brain.nii` file
- **Segmentation**: FreeSurfer `aparc+aseg.nii` parcellation
- **Color LUT**: FreeSurfer color lookup table
- **Region Data**: JSON file with region importance scores from classification step

### 5.6 Output

The visualization generates an interactive HTML file in the `outputs/` directory that can be opened in any web browser.

**Example**: A visual example of the study can be viewed at `src/5_brain_visualization/outputs/brain_v3_1.html`

---

## Complete Pipeline Execution

### Sequential Execution (Recommended for First Run)

Execute each step in order:

```bash
# Step 1: Feature Extraction
cd src/1_radiomics
conda env create -f enviroment.yml
conda activate radiomics
./local_run_pyradiomics.sh

# Step 2: Preprocessing
cd ../2_preprocess_data
conda env create -f environment.yml
conda activate jupyter_venv
jupyter notebook preprocess.ipynb
# Run all cells in the notebook, then close

# Step 3: Classification
cd ../3_classification
conda env create -f environment.yml
conda activate pyclassification
./local_run_train_and_evaluate.sh

# Step 4: Results Visualization
cd ../4_results_viewer
conda env create -f enviroment.yml
conda activate jupyter_venv
jupyter notebook results.ipynb
# Run all cells in the notebook, then close

# Step 5: Brain 3D Visualization
cd ../5_brain_visualization
conda activate brain_visualization
python run_3_1.py
```

### Automated Pipeline (After Initial Setup)

Once environments are created, you can run the pipeline with:

```bash
# From project root
cd src/1_radiomics && conda activate radiomics && ./local_run_pyradiomics.sh && \
cd ../3_classification && conda activate pyclassification && ./local_run_train_and_evaluate.sh
```

Then manually run the preprocessing and results notebooks.

### HPC/SLURM Pipeline

For high-performance computing:

```bash
# Step 1: Submit radiomics job
cd src/1_radiomics
sbatch run_radiomics.sh

# Wait for completion, then run preprocessing notebook

# Step 3: Submit classification job
cd ../3_classification
sbatch sbatch_run_train_and_evaluate.sh

# Wait for completion, then run results notebook
```

---

## Environment Management

### List All Environments
```bash
conda env list
```

### Activate Specific Environment
```bash
conda activate radiomics              # For feature extraction
conda activate jupyter_venv           # For preprocessing and results visualization
conda activate pyclassification       # For classification
conda activate brain_visualization    # For 3D brain visualization
```

### Remove Environment (if needed)
```bash
conda env remove -n radiomics
conda env remove -n jupyter_venv
conda env remove -n pyclassification
conda env remove -n brain_visualization
```

### Update Environment
```bash
conda env update -f environment.yml --prune
```

---

## Troubleshooting

### Common Issues

1. **Environment Activation Fails**
   ```bash
   eval "$(conda shell.bash hook)"
   conda activate <env_name>
   ```

2. **Missing Dependencies**
   ```bash
   conda env update -f environment.yml
   ```

3. **Memory Issues During Classification**
   - Reduce the number of features in preprocessing
   - Use feature selection techniques
   - Increase available RAM or use HPC

4. **SHAP/LIME Computation Slow**
   - Reduce the number of samples for explanation
   - Use approximate SHAP methods
   - Run on HPC with more resources

### Log Files

Check log files for debugging:
- `src/1_radiomics/logs/logfile.txt`: Feature extraction logs
- `src/3_classification/log/`: Classification logs

---

## Citation

If you use this pipeline in your research, please cite:

```bibtex
@software{fep_classification,
  title={First-Episode Psychosis Classification using MRI Radiomics},
  author={Jose Manuel Saborit-Torres},
  year={2025},
  url={https://github.com/jomasator2/First-episode_Psychosis_Clasification}
}
```

---

## License

See LICENSE file for details.

---

## Contact

For questions or issues, please open an issue on GitHub or contact the maintainers.

---
