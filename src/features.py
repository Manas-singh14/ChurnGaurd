import pandas as pd

def clean_total_charges(df: pd.DataFrame) -> pd.DataFrame:
    """Convert TotalCharges to numeric, matching training-time cleaning."""
    df = df.copy()
    df['TotalCharges'] = df['TotalCharges'].replace('', pd.NA)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    return df

def collapse_addon_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse 'No internet service' -> 'No' across addon columns."""
    df = df.copy()
    addon_cols = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
                  'TechSupport', 'StreamingTV', 'StreamingMovies']
    for col in addon_cols:
        df[col] = df[col].replace({'No internet service': 'No'})
    return df

def collapse_multiplelines(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse 'No phone service' -> 'No' in MultipleLines."""
    df = df.copy()
    df['MultipleLines'] = df['MultipleLines'].replace({'No phone service': 'No'})
    return df

def add_tenure_bucket(df: pd.DataFrame) -> pd.DataFrame:
    """Recreate the tenure_bucket feature exactly as done during training."""
    df = df.copy()
    df['tenure_bucket'] = pd.cut(
        df['tenure'],
        bins=[0, 12, 24, 48, 60, 72],
        labels=['0-12mo', '13-24mo', '25-48mo', '49-60mo', '61-72mo'],
        include_lowest=True
    )
    return df

def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all feature engineering steps in the exact order used during training."""
    df = clean_total_charges(df)
    df = collapse_addon_categories(df)
    df = collapse_multiplelines(df)
    df = add_tenure_bucket(df)
    return df