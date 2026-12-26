from load_data import load_ecg_datasets
from preprocess import clean_and_split
from plot_data import save_class_distribution, save_sample_waveforms
from decision_tree import train_decision_tree
from fine_tune import tune_decision_tree
from dt_test import evaluate_model


def main():
    train_df, test_df = load_ecg_datasets("data")
    X_train, X_val, X_test, y_train, y_val, y_test = clean_and_split(train_df, test_df)

    save_class_distribution(y_train, "result_plot/class_distribution.png")
    save_sample_waveforms(X_train, y_train, "result_plot/sample_waveforms.png")

    _, base_metrics = train_decision_tree(X_train, y_train, X_val, y_val)
    print("Base DT Val Metrics:", base_metrics)

    _, tune_df = tune_decision_tree(X_train, y_train)
    print("Top Tuned Configs:\n", tune_df.head())

    test_metrics = evaluate_model(
        model_path="model/decision_tree_best.joblib",
        X_test=X_test,
        y_test=y_test,
    )
    print("Test Metrics:", test_metrics)


if __name__ == "__main__":
    main()