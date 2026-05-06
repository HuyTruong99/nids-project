import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.preprocessing import LabelEncoder

from preprocess import load_data, clean_data, simplify_labels


# =========================
# 1. Load datasets
# =========================
df1 = load_data('../data/dos.csv')
df2 = load_data('../data/brute.csv')

print("\n🔍 RAW labels from brute dataset:")
print(df2['Label'].unique())

# Combine datasets
df = pd.concat([df1, df2], ignore_index=True)

print("\nCombined data shape:", df.shape)


# =========================
# 2. Clean + label
# =========================
df = clean_data(df)
df = simplify_labels(df)

print("\n🔍 Labels AFTER mapping:")
print(df['Label'].value_counts())


# =========================
# 3. Split by class
# =========================
df_normal = df[df['Label'] == 'Normal']
df_dos = df[df['Label'] == 'DoS']
df_brute = df[df['Label'] == 'BruteForce']

# Safety check
if len(df_brute) == 0:
    raise Exception("❌ BruteForce still missing — check preprocessing!")

# =========================
# 4. Balance dataset (IMPORTANT)
# =========================
min_size = min(len(df_normal), len(df_dos), len(df_brute))

df_normal = df_normal.sample(n=min_size, random_state=42)
df_dos = df_dos.sample(n=min_size, random_state=42)
df_brute = df_brute.sample(n=min_size, random_state=42)

df = pd.concat([df_normal, df_dos, df_brute]).sample(frac=1)

print("\n📊 Balanced Distribution:")
print(df['Label'].value_counts())


# =========================
# 5. Feature engineering
# =========================
X = df.drop('Label', axis=1)
y = df['Label']

# Keep ONLY numeric columns (CRITICAL FIX)
X = X.select_dtypes(include=[np.number])

# Clean NaN AFTER selecting numeric
X.replace([np.inf, -np.inf], np.nan, inplace=True)
X.dropna(inplace=True)

# Align labels
y = y.loc[X.index]

print("\nFeature shape:", X.shape)


# =========================
# 6. Save feature columns (VERY IMPORTANT)
# =========================
joblib.dump(X.columns.tolist(), "feature_columns.pkl")


# =========================
# 7. Encode labels
# =========================
le = LabelEncoder()
y = le.fit_transform(y)

# Save encoder
joblib.dump(le, "label_encoder.pkl")

print("\n🔑 Label Mapping:")
for i, label in enumerate(le.classes_):
    print(f"{i} → {label}")


# =========================
# 8. Train/test split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# =========================
# 9. Train model
# =========================
model = RandomForestClassifier(n_estimators=100, random_state=42)

print("\nTraining model...")
model.fit(X_train, y_train)


# =========================
# 10. Evaluate
# =========================
y_pred = model.predict(X_test)

print("\n=== Classification Report ===")
print(classification_report(y_test, y_pred))


# =========================
# 11. Save model
# =========================
joblib.dump(model, "nids_model.pkl")

print("\n✅ Model saved successfully!")
