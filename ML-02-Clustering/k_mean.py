from sklearn.cluster import KMeans
from load_data import load_ptbdb_data
from preprocess import preprocess_features

def fit_kmeans(X_scaled, n_clusters=2, random_state=42):
   model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init="auto")
   labels = model.fit_predict(X_scaled)
   return model, labels

if __name__ == "__main__":
   X, _ = load_ptbdb_data()
   X_scaled, _ = preprocess_features(X)
   model, labels = fit_kmeans(X_scaled, n_clusters=2)
   print("Cluster labels shape:", labels.shape)
   print("Inertia:", round(model.inertia_, 2))