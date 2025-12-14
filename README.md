#  Wine Quality Classification

A comprehensive machine learning project for predicting wine quality using physicochemical properties. This project implements and compares three different classification models (MLP, Random Forest, and SVM) with extensive hyperparameter tuning and preprocessing optimization.

##  Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Models & Performance](#models--performance)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
  - [Quick Prediction](#quick-prediction)
  - [Advanced Usage](#advanced-usage)
  - [Training Models](#training-models)
- [Features](#features)
- [Results](#results)
- [Documentation](#documentation)
- [Authors](#authors)

## Overview

This project tackles the challenge of predicting wine quality based on 11 physicochemical features. We implemented three machine learning models with comprehensive preprocessing pipelines and hyperparameter optimization to achieve the best possible performance.

**Key Highlights:**
- Extensive preprocessing optimization (scaling, feature engineering, outlier treatment)
- Three optimized models: MLP Neural Network, Random Forest, and SVM
- Comprehensive evaluation with cross-validation, learning curves, and LIME explanations
- Production-ready prediction scripts for new data
- Achieved up to **80.86% F1-score** with Random Forest

## Dataset

The dataset contains **6,497 wine samples** with the following features:

### Input Features (11)
- `fixed acidity`
- `volatile acidity`
- `citric acid`
- `residual sugar`
- `chlorides`
- `free sulfur dioxide`
- `total sulfur dioxide`
- `density`
- `pH`
- `sulphates`
- `alcohol`

### Target Variable
- `quality` - Wine quality score (3-9)

### Engineered Features
The project creates additional features to improve model performance:
- `total_acidity` = fixed acidity + volatile acidity
- `free_sulfur_ratio` = free sulfur dioxide / total sulfur dioxide
- `alcohol_density` = alcohol / density

## Models & Performance

### Random Forest (Best Overall)
- **Test Accuracy:** 76.75%
- **Test F1-Score:** 76.75%
- **Validation F1-Score:** 80.86%
- **Training Time:** 134.87 seconds

**Hyperparameters:**
```json
{
  "n_estimators": 200,
  "max_depth": 20,
  "min_samples_split": 5,
  "min_samples_leaf": 1,
  "max_features": "sqrt",
  "bootstrap": true
}
```

### SVM (Polynomial Kernel)
- **Test Accuracy:** 75.75%
- **Test F1-Score:** 75.78%
- **Validation F1-Score:** 75.03%
- **Training Time:** 6.08 seconds

**Hyperparameters:**
```json
{
  "kernel": "poly",
  "C": 100,
  "gamma": 0.1,
  "degree": 2
}
```

### MLP Neural Network
- **Test Accuracy:** 75.25%
- **Test F1-Score:** 73.45%
- **Validation F1-Score:** 73.57%

**Architecture:**
```json
{
  "hidden_layer_sizes": [256, 128, 64],
  "activation": "relu",
  "learning_rate": "constant",
  "learning_rate_init": 0.01,
  "alpha": 0.01
}
```

## 📁 Project Structure

```
FINAL_PROJECT/
├── Wine_Quality_Classification_Luis_&_Miguel.ipynb  # Main analysis notebook
├── Wine Quality Classification.pdf                   # Project report
├── wine_quality.csv                                  # Dataset
│
├── 🔮 Prediction Scripts
│   ├── predict_new_data.py          # Full-featured prediction script
│   ├── quick_predict.py             # Simplified prediction script
│   ├── exemplo_novos_dados.csv      # Example input data
│   └── teste_predicoes.csv          # Example predictions output
│
├── ⚙️ Configuration Files
│   ├── best_params_mlp.json                    # Optimized MLP hyperparameters
│   ├── best_params_rf.json                     # Optimized RF hyperparameters
│   ├── best_params_svm.json                    # Optimized SVM hyperparameters
│   ├── best_preprocessing_config_mlp.json      # MLP preprocessing config
│   ├── best_preprocessing_config_rf.json       # RF preprocessing config
│   └── best_preprocessing_config_svm.json      # SVM preprocessing config
│
├── 📊 Analysis Scripts
│   ├── learning_curves.py                # Learning curve generation
│   ├── learning_curves_fixed.py          # Fixed learning curves
│   └── preprocessing_optimization.py     # Preprocessing experiments
│
├── 📈 Results & Visualizations
│   ├── final_summary_mlp.txt                           # MLP results summary
│   ├── final_summary_rf.txt                            # RF results summary
│   ├── final_summary_svm.txt                           # SVM results summary
│   ├── learning_curves_comparison.png                  # Learning curves plot
│   ├── confusion_matrix_mlp_-_melhor_modelo.png       # Confusion matrix
│   ├── confidence_analysis_mlp_-_melhor_modelo.png    # Confidence analysis
│   ├── features_comparison_mlp_-_melhor_modelo.png    # Feature importance
│   ├── heatmap_gridsearch_rf.png                      # GridSearch heatmap
│   └── lime_*.html                                     # LIME explanations
│
├── 📄 Comparison CSVs
│   ├── comparacao_duplicates.csv
│   ├── comparacao_new_features_pca.csv
│   ├── comparacao_outliers_treatment.csv
│   ├── comparacao_sampling.csv
│   └── comparacao_scaling_methods.csv
│
└── 📚 Documentation
    ├── README.md                    # This file
    ├── GUIA_PREDICOES.md           # Prediction guide (Portuguese)
    └── RESUMO_PREDICOES.md         # Prediction summary (Portuguese)
```

## Installation

### Prerequisites
- Python 3.8+
- pip

### Setup

1. Clone this repository:
```bash
git clone <your-repo-url>
cd FINAL_PROJECT
```

2. Install required packages:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter lime
```

Or create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install pandas numpy scikit-learn matplotlib seaborn jupyter lime
```

## Usage

### Quick Prediction

The easiest way to make predictions on new wine data:

```bash
python quick_predict.py exemplo_novos_dados.csv
```

This will:
- ✅ Train the MLP model with optimized parameters
- ✅ Make predictions on your data
- ✅ Save results to `exemplo_novos_dados_predicoes.csv`
- ✅ Display a summary with confidence scores

### Advanced Usage

For more control over the prediction process:

```bash
# Use a specific model (mlp, rf, or svm)
python predict_new_data.py --input novos_dados.csv --model rf --output predicoes.csv

# Save the trained model for reuse
python predict_new_data.py \
    --input dados.csv \
    --model mlp \
    --save-model modelo.pkl \
    --output predicoes.csv

# Load a previously trained model (much faster!)
python predict_new_data.py \
    --input novos_dados.csv \
    --load-model modelo.pkl \
    --output predicoes.csv
```

### Input Data Format

Your CSV file must contain these 11 columns (in any order):
```
fixed acidity, volatile acidity, citric acid, residual sugar, chlorides,
free sulfur dioxide, total sulfur dioxide, density, pH, sulphates, alcohol
```

See [`exemplo_novos_dados.csv`](exemplo_novos_dados.csv) for an example.

### Output Format

The prediction output includes:
- All original input columns
- `predicted_quality` - Predicted wine quality (3-9)
- `probability_class_X` - Probability for each quality class
- `confidence` - Prediction confidence score (0-1)

### Training Models

To train models from scratch, open the Jupyter notebook:

```bash
jupyter notebook "Wine_Quality_Classification_Luis_&_Miguel.ipynb"
```

The notebook includes:
- Exploratory Data Analysis (EDA)
- Preprocessing experiments
- Hyperparameter tuning with GridSearch
- Model evaluation and comparison
- LIME explanations for interpretability
- Learning curve analysis

## Features

### Preprocessing Pipeline
- **Duplicate Removal:** Configurable duplicate handling
- **Outlier Treatment:** IQR-based outlier detection and removal
- **Feature Engineering:** Creation of domain-specific features
- **Scaling Methods:** StandardScaler, MinMaxScaler, RobustScaler
- **Sampling:** SMOTE for class imbalance (optional)

### Model Optimization
- **GridSearchCV:** Exhaustive hyperparameter search
- **Cross-Validation:** 5-fold stratified CV for robust evaluation
- **Learning Curves:** Training set size vs. performance analysis
- **Feature Importance:** Understanding model decisions

### Interpretability
- **LIME Explanations:** Local interpretable model-agnostic explanations
- **Confusion Matrices:** Detailed error analysis
- **Confidence Analysis:** Prediction reliability assessment
- **Decision Boundaries:** SVM decision boundary visualization

## Results

### Key Findings

1. **Random Forest** achieved the best overall performance with 80.86% validation F1-score
2. **Feature Engineering** significantly improved model performance across all models
3. **Preprocessing optimization** was crucial - different models benefited from different preprocessing strategies
4. **Class Imbalance** was addressed through careful evaluation metrics (F1-score) rather than sampling

### Preprocessing Impact

| Preprocessing Step | Impact on Performance |
|-------------------|----------------------|
| Feature Engineering | +3-5% F1-score |
| Outlier Removal | +1-2% F1-score (model-dependent) |
| Scaling Method | +1-3% F1-score |
| Duplicate Removal | Minimal impact |

### Model Comparison

```
Model          | Test F1 | Val F1  | Training Time
---------------|---------|---------|---------------
Random Forest  | 76.75%  | 80.86%  | 134.87s
SVM (Poly)     | 75.78%  | 75.03%  | 6.08s
MLP            | 73.45%  | 73.57%  | ~60s
```

## Documentation

- **[GUIA_PREDICOES.md](GUIA_PREDICOES.md)** - Complete prediction guide (Portuguese)
- **[RESUMO_PREDICOES.md](RESUMO_PREDICOES.md)** - Quick reference guide (Portuguese)
- **[Wine Quality Classification.pdf](Wine%20Quality%20Classification.pdf)** - Full project report

## Authors

**Luis & Miguel**

Academic Project - Machine Learning Course

---

## License

This project is part of an academic assignment. Feel free to use it for educational purposes.

## Acknowledgments

- Dataset source: Wine Quality Dataset
- Course: Advanced Computing (AC)
- Libraries: scikit-learn, pandas, numpy, matplotlib, seaborn, LIME

---