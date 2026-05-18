import os
import pandas as pd
from config import DATA_PATH
def load_fold(fold_number):
    train_path = os.path.join(DATA_PATH, f"u{fold_number}.base")
    test_path = os.path.join(DATA_PATH, f"u{fold_number}.test")
    columns = ["user_id", "item_id", "rating", "timestamp"]
    train_df = pd.read_csv(train_path, sep="\t", names=columns)
    test_df = pd.read_csv(test_path, sep="\t", names=columns)
    return train_df, test_df
