import pandas as pd
from load_data import load_ptbdb_data
from preprocess import preprocess_features
from k_mean import fit_kmeans
from evaluation import evaluate_clusters

def tune_k(X_scaled, k_values=(2, 3, 4, 5, 6), random_state=42):
   rows = []
   for k in k_values:
       model, labels = fit_kmeans(X_scaled, n_clusters=k, random_state=random_state)
       scores = evaluate_clusters(X_scaled, labels)
       rows.append({
           "k": k,
           "inertia": float(model.inertia_),
           "silhouette_score": scores["silhouette_score"],
           "davies_bouldin_score": scores["davies_bouldin_score"],
       })
   return pd.DataFrame(rows)

if __name__ == "__main__":
   X, _ = load_ptbdb_data()
   X_scaled, _ = preprocess_features(X)
   results_df = tune_k(X_scaled)
   print(results_df.to_string(index=False))