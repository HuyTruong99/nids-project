import pandas as pd
import numpy as np


# =========================
# 1. Load Data
# =========================
def load_data(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()  # fix column spaces
    return df


# =========================
# 2. Clean Data
# =========================
def clean_data(df):
    df.columns = df.columns.str.strip()

    # Replace infinite values
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # ❌ DO NOT dropna here (this was your bug)
    return df


# =========================
# 3. Simplify Labels
# =========================
def simplify_labels(df):

    def map_label(x):
        x = str(x).lower()
        x = x.replace('�', '').strip()  # fix encoding

        # DoS
        if 'dos' in x:
            return 'DoS'

        # 🔥 KEY FIX: ALL web attacks = BruteForce
        if 'web' in x or 'brute' in x or 'xss' in x or 'sql' in x:
            return 'BruteForce'

        # Normal
        if 'benign' in x:
            return 'Normal'

        return 'Normal'

    if 'Label' not in df.columns:
        raise Exception("❌ 'Label' column not found")

    df['Label'] = df['Label'].apply(map_label)
    return df
