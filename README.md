# Breast Cancer Classification

DS471 Machine Learning group project (College of Computing and Informatics).

The project predicts whether a breast mass is **benign** or **malignant** from measurements of cell nuclei, using the
UCI *Breast Cancer Wisconsin (Diagnostic)* dataset (569 samples, 30 numerical features).
Three models are developed and compared: **Logistic Regression**, a **Decision Tree** and a **Neural Network** (scikit-learn `MLPClassifier`).

## Workflow

| Step | Content |
|---|---|
| 1 | Load the data, check quality (missing values, duplicates, invalid values) |
| 2 | Stratified 70% / 15% / 15% split into training, validation and test sets |
| 3 | Exploratory data analysis on the training set (class balance, correlations) |
| 4 | Preprocessing decisions (outliers, scaling, encoding, feature engineering) |
| 5 | Model tuning with 5-fold cross-validation (`GridSearchCV`, F1 score of the malignant class) |
| 6 | Neural Network training and validation curves with early stopping |
| 7 | Model selection on the validation set, then final evaluation on the test set |

## Repository structure

```
.
├── breast_cancer_classification.ipynb   # complete workflow (run from top to bottom)
├── requirements.txt
├── README.md
└── figures/                             # figures saved by the notebook
    ├── eda.png
    ├── features.png
    ├── nn_curves.png
    ├── confusion_matrices.png
    └── roc.png
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook breast_cancer_classification.ipynb
```

The dataset is loaded with `sklearn.datasets.load_breast_cancer`, which contains the UCI Breast Cancer Wisconsin (Diagnostic) data,
so no download is needed. All random seeds are fixed (`random_state=42`). The results in this repository were produced with the package
versions in `requirements.txt`; other versions may change the last decimals of the neural network results.

## Results (test set, 86 samples)

The Neural Network was selected before test evaluation because it had the highest validation F1 score (0.9841).

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.9884 | 1.0000 | 0.9688 | 0.9841 | 0.9983 |
| Decision Tree | 0.9419 | 1.0000 | 0.8438 | 0.9153 | 0.9219 |
| Neural Network | 0.9884 | 1.0000 | 0.9688 | 0.9841 | 0.9884 |

Precision, recall and F1 treat *malignant* as the positive class. The test set is small, so differences of one sample
(1.16 percentage points of accuracy) should not be treated as evidence that one model is better.

## Team contributions

| Team member | Contribution |
|---|---|
| Student 1: `<Bayan>` | Repository setup, README, requirements, data loading, quality checks, data splitting, EDA and preprocessing (notebook sections 1-5) |
| Student 2: `<Samar>` | Logistic Regression and Decision Tree tuning with cross-validation (notebook section 6.1) |
| Student 3: `<Atheer>` | Neural Network tuning, training and validation curves (notebook sections 6.2 and 7) |
| Student 4: `<Sana>` | Validation comparison, final test evaluation, confusion matrices, ROC curves, summary (notebook sections 8-10) and final README |

## References

- Wolberg, W., Mangasarian, O. and Street, N. (1995). *Breast Cancer Wisconsin (Diagnostic)*. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B
- scikit-learn documentation: `load_breast_cancer`, `MLPClassifier`.
