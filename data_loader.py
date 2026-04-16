import pandas as pd

def load_dataset(path):
    """
    Load sensor dataset from CSV file
    """
    try:
        df = pd.read_csv(path)
        print(f"Dataset loaded successfully from {path}")
        return df
    except Exception as e:
        print("Error loading dataset:", e)
        return None