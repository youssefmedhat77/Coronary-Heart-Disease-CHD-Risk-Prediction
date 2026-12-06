# Coronary Heart Disease (CHD) Risk Prediction

A machine learning classification project that explores and compares five algorithms for predicting the 10-year risk of developing Coronary Heart Disease (CHD), using the Framingham Heart Study dataset.

The project focuses on the complete machine learning workflow, including exploratory data analysis, preprocessing, handling class imbalance, model development, hyperparameter tuning, and performance evaluation.

## Project Overview

Predicting coronary heart disease risk is a binary classification problem. The objective is to use demographic, behavioral, and medical features to predict whether an individual is likely to develop CHD within ten years.

This project investigates how different machine learning algorithms perform on an imbalanced dataset and examines the trade-offs between accuracy, precision, recall, F1-score, and ROC-AUC.

Rather than focusing only on accuracy, particular attention is given to identifying positive cases because the dataset contains significantly fewer positive observations than negative ones.

## Dataset

**Dataset:** Framingham Heart Study Dataset

**Source:** [Kaggle - Heart Disease Prediction Using Logistic Regression](https://www.kaggle.com/datasets/dileep070/heart-disease-prediction-using-logistic-regression)

- Total observations: 4,238
- Input features: 15
- Target variable: `TenYearCHD`
- Task: Binary classification

The target variable represents whether an individual developed coronary heart disease within ten years.

### Features

The dataset includes three general categories of features:

| Category | Features |
|---|---|
| Demographic | Male, Age, Education |
| Behavioral | Current Smoker, Cigarettes Per Day |
| Medical | Blood Pressure, Cholesterol, BMI, Glucose, Heart Rate, Diabetes, Hypertension, Stroke History, Blood Pressure Medication |

### Class Distribution

The dataset is imbalanced:

- Class 0: Approximately 84.8%
- Class 1: Approximately 15.2%

This imbalance makes accuracy alone an unreliable measure of model performance. A classifier could achieve relatively high accuracy by predicting the majority class while failing to identify many positive cases.

## Project Structure

```text
CHD-Risk-Prediction/
│
├── Data/
│
├── notebooks/
│   ├── Logistic_regression/
│   │   └── 04_logistic_regression.ipynb
│   │
│   ├── Decision_tree/
│   │   └── 05_decision_tree.ipynb
│   │
│   ├── Random_forest/
│   │   └── 06_random_forest.ipynb
│   │
│   ├── KNN/
│   │   └── 07_knn.ipynb
│   │
│   └── XGBoost/
│       └── 08_xgboost.ipynb
│
├── src/
│   ├── data_preprocessing.py
│   └── model_evaluation.py
│
├── requirements.txt
└── README.md
```

## Machine Learning Workflow

### 1. Exploratory Data Analysis (EDA)

The initial analysis focused on understanding the dataset before applying machine learning algorithms.

The main activities included:

- Inspecting dataset dimensions, data types, and statistical summaries.
- Analyzing the target class distribution.
- Investigating missing values.
- Examining feature distributions and relationships.
- Identifying potential outliers.
- Exploring relationships between input features and the target variable.

Outliers were investigated rather than automatically removed. An unusual observation is not necessarily an incorrect observation, and removing valid observations could discard useful information.

### 2. Data Preprocessing

Preprocessing was implemented using reusable functions in `src/data_preprocessing.py`.

The preprocessing workflow included:

**Missing value imputation**

- Numerical features: Median imputation.
- Categorical features: Most frequent value imputation.

**Categorical encoding**

One-hot encoding was used to convert categorical variables into numerical representations.

For Logistic Regression, one education category was dropped to avoid perfect multicollinearity among the one-hot encoded education features.

For KNN, all education categories were retained because dropping a category changes the feature-space geometry and can affect distance calculations.

**Feature scaling**

StandardScaler was applied to numerical features for algorithms that rely on distances or benefit from scaled inputs:

- Logistic Regression
- K-Nearest Neighbors

Scaling was not required for the tree-based algorithms:

- Decision Tree
- Random Forest
- XGBoost

### 3. Train-Test Split and Data Leakage Prevention

The dataset was divided into training and testing sets:

- Training: 80%
- Testing: 20%
- Random state: 42
- Stratification: Enabled

Stratification preserves approximately the same target class proportions in both sets.

A key design decision was to place preprocessing inside Scikit-learn Pipelines.

This ensures that imputers, encoders, and scalers are fitted using only the training portion of each cross-validation fold, preventing information from validation or test data from leaking into model training.

The test set was kept separate during model development and hyperparameter tuning.

### 4. Model Development

Five classification algorithms were implemented and evaluated.

| Algorithm | Main concept | Important characteristics |
|---|---|---|
| Logistic Regression | Linear classification using the logistic function | Estimates class probabilities and provides an interpretable baseline |
| Decision Tree | Recursive feature and threshold-based splitting | Uses impurity measures such as Gini and Entropy |
| Random Forest | Bagging ensemble of decision trees | Uses bootstrap samples and random feature subsets to reduce variance |
| KNN | Distance-based classification | Predicts using the nearest training observations |
| XGBoost | Gradient boosting ensemble | Builds trees sequentially using gradient and Hessian information to optimize the objective |

#### Understanding the Algorithms

**Logistic Regression**

Logistic Regression estimates the probability of belonging to a class using a linear combination of input features followed by the sigmoid function.

The classification threshold determines how probabilities are converted into predicted classes.

**Decision Tree**

A Decision Tree recursively selects features and split thresholds to reduce impurity. Gini impurity and Entropy can be used to evaluate candidate splits.

The tree grows through successive decisions until its stopping conditions are reached.

**Random Forest**

Random Forest combines multiple decision trees trained on bootstrap samples of the training data.

At each split, a random subset of features is considered. The individual trees are trained independently, and their predictions are aggregated.

This approach reduces the variance associated with an individual decision tree.

**K-Nearest Neighbors (KNN)**

KNN is a distance-based, lazy learning algorithm. Instead of learning model parameters during training, it stores the training observations and uses distances to identify the nearest neighbors when making predictions.

Feature scaling is essential because features with larger numerical ranges can dominate distance calculations.

**XGBoost**

XGBoost uses gradient boosting, where decision trees are constructed sequentially.

Each new tree contributes to improving the predictions of the existing ensemble by using gradient and Hessian information derived from the objective function.

It also incorporates regularization, learning-rate control, and sampling techniques to help control model complexity.

### 5. Handling Class Imbalance

Because the positive class represents only approximately 15.2% of the dataset, class imbalance was an important consideration throughout the project.

The following approaches were investigated:

- `class_weight="balanced"` for applicable Scikit-learn classifiers.
- `scale_pos_weight` for XGBoost.
- F1-score as the hyperparameter tuning objective.

For XGBoost, `scale_pos_weight` increases the relative importance of positive-class errors during training.

These approaches aim to improve minority-class detection, but they can also increase false positives.

### 6. Model Evaluation and Hyperparameter Tuning

All models were evaluated using:

| Metric | Purpose |
|---|---|
| Accuracy | Overall proportion of correct predictions |
| Precision | Proportion of predicted positive cases that are actually positive |
| Recall | Proportion of actual positive cases correctly identified |
| F1-score | Harmonic mean of precision and recall |
| ROC-AUC | Measures the model's ability to distinguish between classes across classification thresholds |

Confusion matrices and classification reports were also used to examine prediction errors.

**Cross-validation**

StratifiedKFold with five folds was used during model selection. It maintains the class distribution across folds.

**Hyperparameter optimization**

GridSearchCV was used for models with manageable search spaces, while RandomizedSearchCV was used for XGBoost because of its larger hyperparameter search space.

The F1-score was selected as the optimization objective to balance precision and recall.

## Model Comparison

The following table presents the final test-set results of the tuned models.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 66.39% | 25.00% | **60.47%** | **35.37%** | **69.62%** |
| Decision Tree | 62.74% | 21.05% | 52.71% | 30.09% | 61.39% |
| Random Forest | **72.05%** | 24.77% | 41.09% | 30.90% | 66.83% |
| KNN | 82.19% | 17.65% | 4.65% | 7.36% | 56.90% |
| XGBoost | 68.51% | 24.63% | 51.94% | 33.42% | 68.41% |

### Results and Observations

**Logistic Regression**

Achieved the highest F1-score, recall, and ROC-AUC among the evaluated models. Despite its relative simplicity, it provided the strongest overall results in this experiment.

**Decision Tree**

Hyperparameter tuning reduced the severe overfitting observed in the baseline tree. However, its final performance remained below Logistic Regression and the ensemble models.

**Random Forest**

Achieved the highest accuracy, but its recall was lower than Logistic Regression, Decision Tree, and XGBoost. This demonstrates why accuracy alone can be misleading when evaluating an imbalanced classification problem.

**KNN**

Achieved relatively high accuracy but performed poorly in detecting the positive class. Its test recall was only 4.65%, showing that the model frequently predicted the majority class correctly while missing most positive cases.

**XGBoost**

Hyperparameter tuning substantially improved positive-class detection. Its test recall increased from 11.63% in the baseline model to 51.94% after tuning. It achieved the second-highest F1-score, although some overfitting remained.

### Final Model Selection

Based on the evaluated test metrics, Logistic Regression achieved the best overall balance between precision and recall, with the highest F1-score of 35.37% and ROC-AUC of 69.62%.

XGBoost was a close competitor, achieving an F1-score of 33.42% and recall of 51.94%.

Random Forest achieved the highest accuracy, but its lower recall illustrates that overall accuracy does not necessarily reflect effective minority-class detection.

Therefore, Logistic Regression is the strongest candidate among the evaluated models based on the selected metrics.

This selection is specific to the current dataset, preprocessing decisions, hyperparameter search spaces, and evaluation setup. It does not establish that Logistic Regression is universally superior to the other algorithms.

## Feature Importance

Feature importance was investigated for the tree-based ensemble models to understand which input features contributed most to their predictions.

**Random Forest**

The most influential features according to impurity-based feature importance included:

1. Age
2. Systolic blood pressure
3. Diastolic blood pressure
4. BMI
5. Total cholesterol

**XGBoost**

Gain-based feature importance identified:

1. Age
2. Prevalent hypertension
3. Systolic blood pressure
4. Diabetes
5. Cigarettes per day

The two models shared some important features but assigned different importance values and rankings.

Feature importance represents model-specific contributions to prediction. It does not establish causation or indicate whether a feature increases or decreases predicted risk.


## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/youssefmedhat77/Coronary-Heart-Disease-CHD-Risk-Prediction.git
cd Coronary-Heart-Disease-CHD-Risk-Prediction
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows:**

```bash
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Add the dataset

Download the Framingham dataset from the source linked above and place `framingham.csv` inside the `data/` directory.

### 5. Run the notebooks

Open the project in Jupyter Notebook or VS Code and execute the notebooks in the `notebooks/` directory.

The notebooks contain the exploration, preprocessing, model training, hyperparameter tuning, and evaluation steps.

## Limitations and Future Improvements

Although the project provides a structured comparison of five classification algorithms, several limitations remain:

- The dataset is imbalanced, and positive-class precision remains relatively low.
- Some overfitting remains in the tuned tree-based models.
- Hyperparameter searches were limited to predefined search spaces and computational budgets.
- The dataset and evaluation results do not establish clinical validity or real-world predictive performance.



## Disclaimer

This project is developed for educational only. It is not a clinically validated diagnostic system and must not be used to make medical decisions.

## Author

**Youssef Medhat**

Mechatronics Engineering | Machine Learning & AI

[GitHub](https://github.com/youssefmedhat77)