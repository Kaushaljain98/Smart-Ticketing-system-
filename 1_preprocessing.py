import pandas as pd
import os
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer, PorterStemmer

# Download required NLTK resources (run once)
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('punkt_tab')
nltk.download('wordnet')

# Initialize NLP tools
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()
stemmer = PorterStemmer()

def clean_text(text):
    """Cleans and normalizes text using basic NLP techniques."""
    if pd.isna(text):
        return ""
    
    # Convert to lowercase
    text = text.lower()

    # Remove URLs, HTML tags, mentions, and hashtags
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[@#]\w+", "", text)

    # Remove digits, punctuation, and special characters
    text = re.sub(r"[^a-z\s]", " ", text)

    # Tokenize text
    tokens = nltk.word_tokenize(text)

    # Remove stopwords and short words
    tokens = [t for t in tokens if t not in stop_words and len(t) > 1]

    # Lemmatize tokens
    tokens = [lemmatizer.lemmatize(t) for t in tokens]

    # Optional: Stem tokens (you can uncomment if needed)
    # tokens = [stemmer.stem(t) for t in tokens]

    # Remove duplicate tokens while preserving order
    seen = set()
    cleaned_tokens = [t for t in tokens if not (t in seen or seen.add(t))]

    # Join tokens back into a single string
    cleaned_text = " ".join(cleaned_tokens).strip()

    return cleaned_text


def preprocess_dataset(input_file):
    """Cleans and preprocesses a CSV dataset using NLP."""
    if not os.path.exists(input_file):
        print(f"File not found: {input_file}")
        return

    print(f"\nProcessing file: {input_file}")
    df = pd.read_csv(input_file)
    df.fillna("", inplace=True)

    # Combine subject and description if available
    if "subject" in df.columns and "description" in df.columns:
        df["text"] = (df["subject"].astype(str) + " " + df["description"].astype(str)).str.strip()
    elif "description" in df.columns:
        df["text"] = df["description"].astype(str)
    elif "subject" in df.columns:
        df["text"] = df["subject"].astype(str)
    else:
        df["text"] = ""

    # Compute description length if missing
    if "description_length" not in df.columns:
        df["description_length"] = df["text"].apply(lambda x: len(str(x).split()))

    # Apply text cleaning
    print("Cleaning and normalizing text...")
    df["text_cleaned"] = df["text"].apply(clean_text)

    # Remove duplicate rows and reset index
    df.drop_duplicates(subset=["text_cleaned"], inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Save processed file
    output_file = os.path.splitext(input_file)[0] + "_processed.csv"
    df.to_csv(output_file, index=False)
    print(f"Saved cleaned dataset -> {output_file} | Shape: {df.shape}")



if __name__ == "__main__":
    print("Smart Ticketing System - NLP Preprocessing\n")

    # List of datasets to process
    dataset_files = [
        "training_data.csv",
        "training_data_with_predictions.csv",
        "training_data_with_fuzzy_sets.csv",
        "training_data_with_fuzzy_categories.csv"
    ]

    # Process all listed datasets
    for file in dataset_files:
        preprocess_dataset(file)

    print("\nAll datasets have been preprocessed successfully.")
