# BreastMNIST Binary Classification

This project implements binary classification (Benign vs Malignant) on the BreastMNIST dataset using two different approaches:
- **Task A**: Random Forest
- **Task B**: Convolutional Neural Network (Deep Learning)

Both models are evaluated through comprehensive ablation studies across three dimensions: model complexity, data augmentation, and training budget.

## Project Organization

```
AMLS_25_26_SN25034386/
│
├── A/                          # Task A: Random Forest Model
│   └── rf_model.py             # RF implementation with ablation study
│
├── B/                          # Task B: CNN Model
│   └── cnn_model.py            # CNN implementation with ablation study
│
├── Datasets/                   # Dataset folder (empty for submission)
│   └── breastmnist.npz         # BreastMNIST dataset (empty for submission)
│
├── main.py                     # Main script to run the entire pipeline
└── README.md                   # Project documentation (this file)
```

---

## Role of Each File

| File | Description |
|------|-------------|
| `main.py` | Main entry point that orchestrates the entire pipeline: data loading, EDA, model training, and comparison |
| `A/rf_model.py` | Random Forest model with ablation experiments |
| `B/cnn_model.py` | CNN model with ablation experiments |

### main.py
- Loads the BreastMNIST dataset
- Performs Exploratory Data Analysis (EDA)
- Generates data augmentation visualizations
- Calls Random Forest experiments (Task A)
- Calls CNN experiments (Task B)
- Compares both models and generates comparison charts

### A/rf_model.py
- Implements data augmentation (rotation, brightness/contrast)
- Extracts HOG features
- Defines Simple and Complex Random Forest configurations
- Runs ablation study on:
  - Model Complexity: Simple (depth=3) vs Complex (depth=15)
  - Feature Engineering: Raw pixels vs HOG vs HOG+Augmentation
  - Training Budget: 25%, 50%, 75%, 100% of training samples
- Generates learning curves and ablation comparison charts

### B/cnn_model.py
- Implements data augmentation (same as RF for fair comparison)
- Defines Simple CNN and Complex CNN architectures
- Runs ablation study on:
  - Model Complexity: Simple vs Complex CNN
  - Data Augmentation: With vs Without
  - Training Budget: 10, 20, 30, 40 epochs
- Generates training curves and ablation comparison charts

---

## Packages Required

The following Python packages are required to run this project:

| Package | Version | Purpose |
|---------|---------|---------|
| `numpy` | ≥1.21.0 | Numerical computations |
| `matplotlib` | ≥3.5.0 | Visualization and plotting |
| `scikit-learn` | ≥1.0.0 | Random Forest, metrics, preprocessing |
| `scikit-image` | ≥0.19.0 | HOG feature extraction, image transformations |
| `tensorflow` | ≥2.10.0 | CNN implementation |

### Installation

```bash
pip install numpy matplotlib scikit-learn scikit-image tensorflow
```

Or using conda:

```bash
conda install numpy matplotlib scikit-learn scikit-image tensorflow
```

---

## How to Run

1. Ensure the dataset `breastmnist.npz` is placed in the `Datasets/` folder.

2. Run the main script:
```bash
python main.py
```

3. The script will automatically:
   - Perform EDA and generate visualization plots
   - Train and evaluate Random Forest models (Task A)
   - Train and evaluate CNN models (Task B)
   - Generate comparison results

---

## Output Files

After running `main.py`, the following files will be generated:

### EDA Outputs (root directory)
- `eda_01_label_distribution.png` - Class distribution across train/val/test splits
- `eda_02_sample_images.png` - Sample images from each class
- `eda_03_augmentation_examples.png` - Data augmentation examples

### Random Forest Outputs (A/ folder)
- `rf_learning_curves.png` - Learning curves for key experiments
- `rf_ablation_comparison.png` - Ablation study bar charts

### CNN Outputs (B/ folder)
- `cnn_training_curves.png` - Loss and accuracy curves during training
- `cnn_ablation_comparison.png` - Ablation study bar charts

### Comparison Output (root directory)
- `comparison_rf_vs_cnn.png` - Side-by-side comparison of RF and CNN baseline models

---

## Dataset Information

- **Source**: MedMNIST (https://medmnist.com/)
- **Task**: Binary Classification (Benign vs Malignant)
- **Image Size**: 28 × 28 pixels (grayscale)
- **Total Samples**: 780
  - Training: 546 (70%)
  - Validation: 78 (10%)
  - Test: 156 (20%)
- **Class Distribution**: Imbalanced (~73% Malignant, ~27% Benign)

---

