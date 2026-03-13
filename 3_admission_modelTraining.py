import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

# File paths
DATA_FILE = "training_data_processed.csv"
PRIORITY_MODEL = "priority_model.pkl"
ADMISSION_MODEL = "admission_model.pkl"
OUTPUT_FILE = "training_data_with_predictions.csv"

# Load processed dataset
print(f"Loading dataset: {DATA_FILE}")
df = pd.read_csv(DATA_FILE)

# Check for required columns
required_columns = [
    "text_cleaned", "category", "department", "contact",
    "has_attachment", "description_length", "admission_chance"
]
for col in required_columns:
    if col not in df.columns:
        raise ValueError(f"Missing column '{col}' in dataset. Please run preprocessing first.")

# Load trained priority model
print("Loading trained priority model...")
priority_model = joblib.load(PRIORITY_MODEL)

# Predict priority labels from text
print("Predicting priorities using NLP model...")
df["predicted_priority"] = priority_model.predict(df["text_cleaned"].fillna("").astype(str))

# Define input features and target variable
feature_columns = [
    "predicted_priority", "category", "department",
    "contact", "has_attachment", "description_length"
]
X = df[feature_columns].copy()
y = df["admission_chance"].astype(int)

# Define categorical and numerical features
categorical = ["predicted_priority", "category", "department", "contact", "has_attachment"]
numerical = ["description_length"]

# Build preprocessing pipeline
preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ("num", StandardScaler(), numerical)
])

# Complete model pipeline
pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", LogisticRegression(solver="liblinear"))
])

# Split data for training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train the admission model
print("Training the admission likelihood model...")
pipeline.fit(X_train, y_train)

# Predict admission probabilities (0–100%)
df["predicted_admission_chance"] = (pipeline.predict_proba(X)[:, 1] * 100).round(2)

# Save the trained model
joblib.dump(pipeline, ADMISSION_MODEL)
print(f"Model saved as: {ADMISSION_MODEL}")

# Save dataset with predictions
df.to_csv(OUTPUT_FILE, index=False)
print(f"Predictions saved to: {OUTPUT_FILE} (shape: {df.shape})")

print("\nTraining completed successfully.")
