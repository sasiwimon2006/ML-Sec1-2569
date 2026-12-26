from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.tree import plot_tree
from load_data import CLASS_NAMES


def evaluate_model(
    model_path: str,
    X_test,
    y_test,
    report_csv: str = "result_csv/test_classification_report.csv",
    cm_plot: str = "result_plot/confusion_matrix.png",
    tree_plot: str = "result_plot/decision_tree_top.png",
):
    clf = joblib.load(model_path)
    y_pred = clf.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

    labels = sorted(np.unique(np.concatenate([y_test, y_pred])))
    target_names = [CLASS_NAMES.get(int(c), str(c)) for c in labels]

    report_dict = classification_report(
        y_test, y_pred, labels=labels, target_names=target_names, output_dict=True, zero_division=0
    )
    Path(report_csv).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(report_dict).transpose().to_csv(report_csv)

    cm = confusion_matrix(y_test, y_pred, labels=labels)
    Path(cm_plot).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 7))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=target_names)
    disp.plot(ax=ax, cmap="Blues", values_format="d", xticks_rotation=25)
    plt.title("ECG Decision Tree Confusion Matrix")
    plt.tight_layout()
    plt.savefig(cm_plot, dpi=150)
    plt.close()

    plt.figure(figsize=(20, 8))
    plot_tree(clf, max_depth=3, filled=True, fontsize=8)
    plt.title("Decision Tree (Top 3 Levels)")
    plt.tight_layout()
    plt.savefig(tree_plot, dpi=150)
    plt.close()

    return {"test_accuracy": float(acc), "test_macro_f1": float(macro_f1)}