from typing import Tuple
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def split_60_20_20(
    df: pd.DataFrame,
    target_col: str = "Class",
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:

    X = df.drop(columns=[target_col])
    y = df[target_col]

    # 40% temp, 60% training
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=random_state
    )
    # 40%temp = 20% val + 20% test
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=random_state
    )
    return X_train, X_val, X_test, y_train, y_val, y_test

#maunlly imitate pipeline.
def fit_scale_time_amount_for_if(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    time_col: str = "Time",
    amount_col: str = "Amount"
):

    scaler_time = StandardScaler()
    scaler_amt = StandardScaler()

    # train fit
    X_train[time_col] = scaler_time.fit_transform(X_train[[time_col]])
    X_train[amount_col] = scaler_amt.fit_transform(X_train[[amount_col]])

    # val/test transform
    X_val[time_col] = scaler_time.transform(X_val[[time_col]])
    X_val[amount_col] = scaler_amt.transform(X_val[[amount_col]])

    X_test[time_col] = scaler_time.transform(X_test[[time_col]])
    X_test[amount_col] = scaler_amt.transform(X_test[[amount_col]])

    return X_train, X_val, X_test