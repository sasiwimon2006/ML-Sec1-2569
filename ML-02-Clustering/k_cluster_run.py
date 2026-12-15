from pathlib import Path
from load_data import load_ptbdb_data
from preprocess import preprocess_features
from k_mean import fit_kmeans
from tune_kmean import tune_k
from plot_result import plot_tuning_metrics, plot_pca_clusters

def main(data_dir=".", out_figures="figures", out_results="results", best_k=2):
   X, _ = load_ptbdb_data(data_dir=data_dir)
   X_scaled, _ = preprocess_features(X)
   results_df = tune_k(X_scaled)
   results_path = Path(out_results)
   results_path.mkdir(parents=True, exist_ok=True)
   csv_file = results_path / "k_tuning_results.csv"
   results_df.to_csv(csv_file, index=False)
   p1 = plot_tuning_metrics(results_df, out_dir=out_figures)
   _, labels = fit_kmeans(X_scaled, n_clusters=best_k)
   p2 = plot_pca_clusters(X_scaled, labels, k=best_k, out_dir=out_figures)
   print("=== K-Means Clustering Pipeline Completed ===")
   print(results_df.to_string(index=False))
   print("Saved results:", csv_file)
   print("Saved figures:", p1, "and", p2)

if __name__ == "__main__":
   main()