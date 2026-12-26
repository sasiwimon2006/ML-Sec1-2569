from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier


def tune_decision_tree(
    X_train,
    y_train,
    out_csv: str = "result_csv/fine_tune_results.csv",
    best_model_path: str = "model/decision_tree_best.joblib",
):
    param_grid = [
        {"max_depth": 8, "min_samples_leaf": 5, "criterion": "gini"},
        {"max_depth": 12, "min_samples_leaf": 5, "criterion": "gini"},
        {"max_depth": 16, "min_samples_leaf": 2, "criterion": "gini"},
        {"max_depth": 12, "min_samples_leaf": 5, "criterion": "entropy"},
        {"max_depth": 16, "min_samples_leaf": 5, "criterion": "entropy"},
    ]

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    rows = []
    best_score = -1.0
    best_model = None

    for params in param_grid:
        clf = DecisionTreeClassifier(
            class_weight="balanced",
            random_state=42,
            **params,
        )
        scores = cross_val_score(clf, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=-1)
        mean_f1 = float(scores.mean())
        rows.append({**params, "cv_macro_f1": mean_f1})

        if mean_f1 > best_score:
            best_score = mean_f1
            clf.fit(X_train, y_train)
            best_model = clf

    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    results_df = pd.DataFrame(rows).sort_values("cv_macro_f1", ascending=False)
    results_df.to_csv(out_csv, index=False)

    Path(best_model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, best_model_path)
    return best_model, results_df