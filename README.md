# CHD Risk Prediction Using Logistic Regression

## Project Overview

This project explores the use of machine learning to predict the 10-year risk of Coronary Heart Disease (CHD) using the Framingham Heart Study dataset.

The project focuses on building and evaluating a Logistic Regression classification model, with particular attention to data preprocessing, class imbalance, and model evaluation.

## Dataset

The dataset contains **4,238 records** and **16 columns**, including 15 input features and one target variable.

- **Target:** `TenYearCHD`
- **Target values:** 0 (No CHD event) and 1 (CHD event)

The input features include demographic, behavioral, and medical information such as age, smoking habits, blood pressure, cholesterol, BMI, and glucose levels.

## Dataset Source

The dataset was obtained from Kaggle:

[Framingham Heart Study Dataset](https://www.kaggle.com/datasets/dileep070/heart-disease-prediction-using-logistic-regression)

The dataset is not included in this repository. Users should download it from the original source and place the CSV file inside the `data/` directory.

## Project Structure

```text
CHD-Risk-Prediction/
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_manual_data_preprocessing.ipynb
│   ├── 03_pipeline_preprocessing.ipynb
│   └── 04_model_evaluation.ipynb
│
├── data/                 # Local dataset (not tracked)
├── models/               # Saved models (not tracked)
│
├── .gitignore
├── README.md
└── requirements.txt
```

## Project Workflow

### 1. Exploratory Data Analysis

- Examined dataset structure and statistical properties.
- Analyzed missing values and duplicate records.
- Investigated feature distributions and potential outliers.
- Explored correlations and relationships between features and the target variable.
- Identified class imbalance in the target variable.

### 2. Manual Data Preprocessing

Implemented preprocessing manually, including:

- Separating input features and target variable.
- Stratified train-test splitting.
- Missing-value imputation using median and most-frequent strategies.
- Standardization of numerical features.

### 3. Automated Data Preprocessing

Implemented an automated preprocessing workflow using Scikit-learn:

- `Pipeline`
- `ColumnTransformer`
- `SimpleImputer`
- `StandardScaler`

Combined preprocessing and Logistic Regression into a reusable pipeline.

### 4. Model Evaluation and Improvement

Evaluated different Logistic Regression configurations and experimented with:

- Original Logistic Regression.
- Class weighting using `class_weight='balanced'`.
- Decision-threshold adjustment.
- Stratified K-Fold cross-validation.
- Hyperparameter tuning using `GridSearchCV`.

Evaluation metrics included accuracy, precision, recall, F1-score, confusion matrix, and ROC-AUC.

## Results

The project demonstrated how class imbalance can affect classification performance, particularly when identifying the minority class.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Original Logistic Regression | 84.91% | 52.94% | 6.98% | 12.33% |
| Balanced Logistic Regression | 66.98% | 24.92% | 58.14% | 34.88% |
| Tuned Logistic Regression | 66.16% | 24.52% | 58.91% | 34.62% |

The original model achieved higher accuracy but had very low recall for the CHD-positive class.

Using class weighting substantially improved recall and F1-score, although this came with a reduction in accuracy.

The tuned model used `C=0.01` and `class_weight='balanced'`, selected through GridSearchCV.

## Key Takeaways

- Accuracy alone can be misleading when working with imbalanced classification datasets.
- Precision and recall provide additional insight into classification performance.
- Preprocessing pipelines help organize and standardize machine learning workflows.
- Cross-validation and hyperparameter tuning help evaluate model configurations more systematically.
- Model performance involves trade-offs between different evaluation metrics.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## Limitations

- The dataset contains missing values and an imbalanced target variable.
- The evaluation results are specific to the available dataset and experimental setup.
- This project is educational and is not intended for clinical diagnosis or medical decision-making.
- The test set was evaluated across multiple experiments during model development and was not kept as a completely untouched final holdout.