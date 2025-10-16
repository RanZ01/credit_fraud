import pandas as pd
from sklearn.model_selection import train_test_split

from src.preprocessing import (
    split_60_20_20,
    fit_scale_time_amount_for_if,
)
from src.models import logistic_regression_pipeline, random_forest_pipeline, isolation_forest_model
from src.evaluation import (
    evaluate_supervised_with_val_threshold,
    evaluate_isolation_forest,
)

print("[Main] Load data")
df = pd.read_csv("data/creditcard.csv")

print("[Main] split 60/20/20 (train/val/test)")
X_train, X_val, X_test, y_train, y_val, y_test = split_60_20_20(
    df, target_col="Class", random_state=42
)

feature_names = X_train.columns.tolist()

print("\n===== Logistic Regression =====")
lr_search = logistic_regression_pipeline(X_train, y_train, feature_names)
evaluate_supervised_with_val_threshold(
    model=lr_search.best_estimator_,
    X_val=X_val,
    y_val=y_val,
    X_test=X_test,
    y_test=y_test,
    #model_name="LogisticRegression"
    model_name="LogisticRegression_SMOTE"
)


# print("\n===== Random Forest =====")
# rf_search = random_forest_pipeline(X_train, y_train, feature_names)
# evaluate_supervised_with_val_threshold(
#     model=rf_search.best_estimator_,
#     X_val=X_val,
#     y_val=y_val,
#     X_test=X_test,
#     y_test=y_test,
#     #model_name="RandomForest_RUS"
#     model_name="RandomForest_BW"
# )


# print("\n===== Isolation Forest =====")
# X_train_if, X_val_if, X_test_if = fit_scale_time_amount_for_if(
#     X_train.copy(), X_val.copy(), X_test.copy(),
#     time_col="Time", amount_col="Amount"
# )
#
# if_model = isolation_forest_model(X_train_if)
# evaluate_isolation_forest(if_model, X_test_if, y_test, model_name="IsolationForest")