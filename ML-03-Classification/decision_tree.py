from pathlib import Path
import joblib
from sklearn.metrics import accuracy_score, f1_score
from sklearn.tree import DecisionTreeClassifier


def train_decision_tree(
    X_train,
    y_train,
    X_val,
    y_val,
    max_depth: int = 12,
    min_samples_split: int = 10,
    min_samples_leaf: int = 5,
    criterion: str = "gini",
    class_weight="balanced",
    random_state: int = 42,
    model_path: str = "model/decision_tree_ecg.joblib",
):
    clf = DecisionTreeClassifier(
        criterion=criterion,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        class_weight=class_weight,
        random_state=random_state,
    )
    clf.fit(X_train, y_train)

    val_pred = clf.predict(X_val)
    metrics = {
        "val_accuracy": float(accuracy_score(y_val, val_pred)),
        "val_macro_f1": float(f1_score(y_val, val_pred, average="macro", zero_division=0)),
    }

    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, model_path)
    return clf, metrics