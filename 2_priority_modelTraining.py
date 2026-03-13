import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score
import joblib

# -----------------------------
# CONFIG
# -----------------------------
DATA_FILE = "training_data_processed.csv"     # from Step 1
MODEL_FILE = "priority_model.pkl"              # output model

# -----------------------------
# LOAD & PREPARE DATA
# -----------------------------
print(f"Loading dataset: {DATA_FILE}")
df = pd.read_csv(DATA_FILE)

if "text_cleaned" not in df.columns or "priority" not in df.columns:
    raise ValueError("Expected columns 'text_cleaned' and 'priority' not found.")

# Drop empty rows
df = df[df["text_cleaned"].fillna("").str.strip() != ""]
df = df[df["priority"].fillna("").str.strip() != ""]
print(f"Samples used for training: {len(df)}")

X = df["text_cleaned"]
y = df["priority"].astype(str)

# -----------------------------
# SPLIT DATA
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -----------------------------
# BUILD PIPELINE
# -----------------------------
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=3000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        stop_words="english")),
    ("clf", LogisticRegression(
        class_weight="balanced",
        solver="liblinear",
        random_state=42))
])

# -----------------------------
# TRAIN MODEL
# -----------------------------
print("Training priority prediction model...")
pipeline.fit(X_train, y_train)

# -----------------------------
# EVALUATE
# -----------------------------
y_pred = pipeline.predict(X_test)
print("\n--- Evaluation ---")
print(classification_report(y_test, y_pred))
print("Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")

# -----------------------------
# SAVE MODEL
# -----------------------------
joblib.dump(pipeline, MODEL_FILE)
print(f"\nModel saved as: {MODEL_FILE}")
