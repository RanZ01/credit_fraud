import time
from typing import List

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler


def _numeric_preprocessor(numeric_cols: List[str]) -> ColumnTransformer:
    # Standardization only for time and amount.

    return ColumnTransformer(
        transformers=[("scale", StandardScaler(), numeric_cols)],
        remainder="passthrough",
        verbose_feature_names_out=False
    )


def logistic_regression_pipeline(X_train, y_train, feature_names: List[str]):

    numeric_cols = [c for c in ["Time", "Amount"] if c in feature_names]
    preproc = _numeric_preprocessor(numeric_cols)

    pipe = ImbPipeline(steps=[
        ("prep", preproc),
        ("resample", SMOTE(random_state=42)),
        ("clf", LogisticRegression(max_iter=1000, n_jobs=-1, random_state=42))
    ])

    param_grid = {
        "resample__sampling_strategy": [0.05, 0.1],
        "clf__C": [2.3e-6],
        #"clf__solver": ["lbfgs"],  # default
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    t0 = time.perf_counter()
    search = GridSearchCV(
        pipe, param_grid, cv=cv, scoring="roc_auc",
        n_jobs=-1, verbose=3
    )
    print("[LR] grid search start (SMOTE)")
    #print("[LR] grid search start(Balanced Weight)")
    search.fit(X_train, y_train)
    print("[LR] best params:", search.best_params_)
    print(f"[LR] done in {time.perf_counter() - t0:.2f}s")
    return search


def random_forest_pipeline(X_train, y_train, feature_names: List[str]):

    pipe = ImbPipeline(steps=[
        #("under", RandomUnderSampler(random_state=42)),
        ("clf", RandomForestClassifier(
            n_jobs=-1,
            random_state=42,
            class_weight = 'balanced'
        ))
    ])

    param_grid = {
        #"under__sampling_strategy": [0.3],
        "clf__n_estimators": [300],
        "clf__max_depth": [20],
        "clf__min_samples_leaf": [2],
        "clf__min_samples_split": [2], #Using RUS should rise min_samples_split and min_samples_leaf to avoid overfit.
        #"clf__max_features": ["sqrt"] #default
    }

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    t0 = time.perf_counter()
    search = GridSearchCV(
        pipe, param_grid, cv=cv, scoring="average_precision",
        n_jobs=-1, verbose=3
    )
    print("[RF] grid search start (Balanced Weight)")
    #print("[RF] grid search start (RUS)")
    search.fit(X_train, y_train)
    print("[RF] best params:", search.best_params_)
    print(f"[RF] done in {time.perf_counter() - t0:.2f}s")
    return search


def isolation_forest_model(X_train):

    model = IsolationForest(
        n_estimators=400,
        max_samples='auto',
        contamination=0.008,
        random_state=42,
        n_jobs=-1
    )
    print("[IF] fit start")
    t0 = time.perf_counter()
    model.fit(X_train)
    print(f"[IF] fit done in {time.perf_counter() - t0:.2f}s")
    return model