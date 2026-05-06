import pandas as pd
import numpy as np
import joblib
import time

from preprocess import load_data, clean_data, simplify_labels


# =========================
# 1. Load model + encoder + features
# =========================
model = joblib.load("nids_model.pkl")
le = joblib.load("label_encoder.pkl")
feature_columns = joblib.load("feature_columns.pkl")


# =========================
# 2. Load data
# =========================
df1 = load_data("../data/dos.csv")
df2 = load_data("../data/brute.csv")

df = pd.concat([df1, df2], ignore_index=True)


# =========================
# 3. Clean + label
# =========================
df = clean_data(df)
df = simplify_labels(df)


# =========================
# 4. Prepare features
# =========================
X = df[feature_columns].copy()
y = df["Label"]

# Clean again (same as training)
X.replace([np.inf, -np.inf], np.nan, inplace=True)
X.dropna(inplace=True)

y = y.loc[X.index]


# =========================
# 5. Label mapping
# =========================
labels_map = {i: label for i, label in enumerate(le.classes_)}

print("\n🔑 Label Mapping:", labels_map)
print("\n📊 Data Distribution:")
print(df["Label"].value_counts())


# =========================
# 6. Balanced sampling (important)
# =========================
df_normal = df[df["Label"] == "Normal"]
df_dos = df[df["Label"] == "DoS"]
df_brute = df[df["Label"] == "BruteForce"]

min_size = min(len(df_normal), len(df_dos), len(df_brute))

df_normal = df_normal.sample(n=min_size)
df_dos = df_dos.sample(n=min_size)
df_brute = df_brute.sample(n=min_size)

df_balanced = pd.concat([df_normal, df_dos, df_brute]).sample(frac=1)


# =========================
# 7. Detection loop
# =========================
print("\n🚨 Live Intrusion Detection System:\n")

for i in range(10):

    row = df_balanced.iloc[i]

    sample = row[feature_columns].values.reshape(1, -1)

    pred = model.predict(sample)[0]

    predicted = labels_map[pred]
    actual = row["Label"]

    print(f"Packet {i+1}: Actual = {actual} → Predicted = {predicted}")

    time.sleep(1)
