from sklearn.preprocessing import StandardScaler
from load_data import load_ptbdb_data

def preprocess_features(X):
   X_clean = X.fillna(X.median(numeric_only=True))
   scaler = StandardScaler()
   X_scaled = scaler.fit_transform(X_clean)
   return X_scaled, scaler

if __name__ == "__main__":
   X, _ = load_ptbdb_data()
   X_scaled, _ = preprocess_features(X)
   print("X_scaled shape:", X_scaled.shape)
   print("Mean (approx 0):", X_scaled.mean().round(4))
   print("Std (approx 1):", X_scaled.std().round(4))