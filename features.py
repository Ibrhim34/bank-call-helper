import numpy as np

def add_features(df):
    df = df.copy()
    df["contacted_before"] = (df["pdays"] != -1).astype(int)
    # balance is very skewed and can be negative
    df["balance"] = np.sign(df["balance"]) * np.log1p(df["balance"].abs())
    return df
