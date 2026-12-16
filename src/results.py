import os
import pandas as pd


def save_scores(path, rows):
    
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    runs = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    runs = pd.concat([runs, pd.DataFrame(rows)], ignore_index=True)
    runs.to_csv(path, index=False)
    return runs