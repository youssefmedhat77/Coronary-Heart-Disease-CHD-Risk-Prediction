
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer


def create_preprocessor(
    numerical_features,
    categorical_features,
    scale_numeric=True,
    drop_education_first=True
):
    # Separate binary features from education
    binary_features = [
        feature for feature in categorical_features
        if feature != "education"
    ]

    # Numerical preprocessing
    numerical_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:
        numerical_steps.append(
            ("scaler", StandardScaler())
        )

    numerical_pipeline = Pipeline(steps=numerical_steps)

    # Binary categorical preprocessing
    binary_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent"))
    ])

    # Education preprocessing
    education_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            drop="first" if drop_education_first else None
        ))
    ])

    # Combine all preprocessing pipelines
    preprocessor = ColumnTransformer(transformers=[
        ("num", numerical_pipeline, numerical_features),
        ("binary", binary_pipeline, binary_features),
        ("education", education_pipeline, ["education"])
    ])

    return preprocessor