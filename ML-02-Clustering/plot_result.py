from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from load_data import load_ptbdb_data
from preprocess import preprocess_features
from k_mean import fit_kmeans
from tune_kmean import tune_k

def plot_tuning_metrics(results_df, out_dir="figures"):
   out_path = Path(out_dir)
   out_path.mkdir(parents=True, exist_ok=True)
   fig, axes = plt.subplots(1, 3, figsize=(15, 4))
   axes[0].plot(results_df["k"], results_df["inertia"], marker="o")
   axes[0].set_title("Inertia vs k")
   axes[0].set_xlabel("k")
   axes[0].set_ylabel("Inertia")
   axes[1].plot(results_df["k"], results_df["silhouette_score"], marker="o")
   axes[1].set_title("Silhouette Score vs k")
   axes[1].set_xlabel("k")
   axes[1].set_ylabel("Silhouette Score")
   axes[2].plot(results_df["k"], results_df["davies_bouldin_score"], marker="o")
   axes[2].set_title("Davies-Bouldin vs k")
   axes[2].set_xlabel("k")
   axes[2].set_ylabel("Davies-Bouldin")
   plt.tight_layout()
   save_path = out_path / "k_tuning.png"
   plt.savefig(save_path, dpi=150)
   plt.close(fig)
   return save_path

def plot_pca_clusters(X_scaled, labels, k=2, out_dir="figures"):
   out_path = Path(out_dir)
   out_path.mkdir(parents=True, exist_ok=True)
   pca = PCA(n_components=2, random_state=42)
   coords = pca.fit_transform(X_scaled)
   fig, ax = plt.subplots(figsize=(7, 5))
   scatter = ax.scatter(coords[:, 0], coords[:, 1], c=labels, cmap="viridis", s=8, alpha=0.6)
   ax.set_title(f"K-Means Clusters (k={k}) - PCA 2D")
   ax.set_xlabel("PC 1")
   ax.set_ylabel("PC 2")
   plt.colorbar(scatter, ax=ax, label="Cluster")
   plt.tight_layout()
   save_path = out_path / f"pca_clusters_k{k}.png"
   plt.savefig(save_path, dpi=150)
   plt.close(fig)
   return save_path

if __name__ == "__main__":
   X, _ = load_ptbdb_data()
   X_scaled, _ = preprocess_features(X)
   results_df = tune_k(X_scaled)
   p1 = plot_tuning_metrics(results_df)
   _, labels_k2 = fit_kmeans(X_scaled, n_clusters=2)
   p2 = plot_pca_clusters(X_scaled, labels_k2, k=2)
   print("Saved figures:", p1, "and", p2)