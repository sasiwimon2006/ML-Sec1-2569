from sklearn.metrics import davies_bouldin_score, silhouette_score
from load_data import load_ptbdb_data
from preprocess import preprocess_features
from k_mean import fit_kmeans

def evaluate_clusters(X_scaled, labels):
   sil_score = silhouette_score(X_scaled, labels)
   db_score = davies_bouldin_score(X_scaled, labels)
   return {
       "silhouette_score": float(sil_score),
       "davies_bouldin_score": float(db_score),
   }

if __name__ == "__main__":
   X, _ = load_ptbdb_data()
   X_scaled, _ = preprocess_features(X)
   _, labels = fit_kmeans(X_scaled, n_clusters=2)
   metrics = evaluate_clusters(X_scaled, labels)
   print("Silhouette Score:", round(metrics["silhouette_score"], 4))
   print("Davies-Bouldin Index:", round(metrics["davies_bouldin_score"], 4))