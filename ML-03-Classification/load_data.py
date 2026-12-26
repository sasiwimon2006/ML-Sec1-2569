from pathlib import Path
import pandas as pd

CLASS_NAMES = {
    0: "N (Normal)",
    1: "S (Supraventricular)",
    2: "V (Ventricular)",
    3: "F (Fusion)",
    4: "Q (Unknown)",
}


def load_ecg_datasets(data_dir: str = "data"):
    base = Path(data_dir)
    train_path = base / "mitbih_train.csv"
    test_path = base / "mitbih_test.csv"

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"ไม่พบไฟล์ mitbih_train.csv หรือ mitbih_test.csv ในโฟลเดอร์: {base.resolve()}"
        )

    train_df = pd.read_csv(train_path, header=None)
    test_df = pd.read_csv(test_path, header=None)
    return train_df, test_df