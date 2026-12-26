import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def clean_and_split(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    val_size: float = 0.2,
    random_state: int = 42,
):
    train_df = train_df.drop_duplicates().dropna().copy()
    test_df = test_df.dropna().copy()

    X_full = train_df.iloc[:, :-1].to_numpy(dtype=np.float32)
    y_full = train_df.iloc[:, -1].to_numpy(dtype=np.int64)

    X_test = test_df.iloc[:, :-1].to_numpy(dtype=np.float32)
    y_test = test_df.iloc[:, -1].to_numpy(dtype=np.int64)

    X_train, X_val, y_train, y_val = train_test_split(
        X_full,
        y_full,
        test_size=val_size,
        stratify=y_full,
        random_state=random_state,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test