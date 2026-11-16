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
