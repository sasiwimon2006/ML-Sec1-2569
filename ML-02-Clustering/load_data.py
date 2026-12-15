from pathlib import Path
import pandas as pd

def load_ptbdb_data(data_dir: str = "."):
   base_path = Path(data_dir)
   normal_df = pd.read_csv(base_path / "ptbdb_normal.csv", header=None)
   abnormal_df = pd.read_csv(base_path / "ptbdb_abnormal.csv", header=None)
   df = pd.concat([normal_df, abnormal_df], ignore_index=True)
   X = df.iloc[:, :-1]
   y = df.iloc[:, -1]
   return X, y

if __name__ == "__main__":
   X, y = load_ptbdb_data()
   print("y counts:\n", y.value_counts())