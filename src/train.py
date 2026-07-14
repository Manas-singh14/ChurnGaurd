import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier

from src.features import prepare_features

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL_OUTPUT_PATH = Path(__file__).resolve().parent.parent / "models" / "churn_pipeline.pkl"


def build_pipeline(numeric_features, categorical_features):
    preprocessor = ColumnTransformer(transformers=[
        ('num', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ]), numeric_features),
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(handle_unknown='ignore'))
        ]), categorical_features)
    ])
    return Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', XGBClassifier(random_state=42))  # plug in your tuned params from RandomizedSearchCV
    ])


def main():
    df = pd.read_csv(DATA_PATH)
    df = prepare_features(df)              # collapses categories, adds tenure_bucket
    df['Churn'] = (df['Churn'] == 'Yes').astype(int)   # convert target here, once

    X = df.drop(columns=['Churn', 'customerID'])
    y = df['Churn']

    numeric_features = ['tenure', 'MonthlyCharges', 'TotalCharges']
    categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = build_pipeline(numeric_features, categorical_features)
    pipeline.fit(X_train, y_train)

    joblib.dump(pipeline, MODEL_OUTPUT_PATH)
    print(f"Model saved to {MODEL_OUTPUT_PATH}")


if __name__ == '__main__':
    main()