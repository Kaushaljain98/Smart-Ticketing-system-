import pandas as pd
import numpy as np
import skfuzzy as fuzz
import matplotlib.pyplot as plt

def apply_fuzzy_categories(input_csv="training_data_with_predictions.csv",
                           output_csv="training_data_with_fuzzy_sets.csv"):
    """
    Applies fuzzy logic classification on admission chances to categorize them
    into 'Low', 'Medium', and 'High' using triangular membership functions.
    """

    # Load dataset
    print(f"Loading dataset: {input_csv}")
    df = pd.read_csv(input_csv)

    if "predicted_admission_chance" not in df.columns:
        raise ValueError("The input CSV must contain 'predicted_admission_chance' column.")

    chances = df["predicted_admission_chance"].values

    # Define fuzzy sets for admission chance (0–100)
    x_chance = np.arange(0, 101, 1)
    low = fuzz.trimf(x_chance, [0, 0, 50])
    medium = fuzz.trimf(x_chance, [30, 50, 70])
    high = fuzz.trimf(x_chance, [50, 100, 100])

    # Fuzzy classification for each record
    fuzzy_labels = []
    for val in chances:
        low_score = fuzz.interp_membership(x_chance, low, val)
        medium_score = fuzz.interp_membership(x_chance, medium, val)
        high_score = fuzz.interp_membership(x_chance, high, val)

        # Select category with highest membership
        max_score = max(low_score, medium_score, high_score)
        if max_score == low_score:
            fuzzy_labels.append("Low")
        elif max_score == medium_score:
            fuzzy_labels.append("Medium")
        else:
            fuzzy_labels.append("High")

    # Add fuzzy category to DataFrame
    df["fuzzy_category"] = fuzzy_labels

    # Save categorized dataset
    df.to_csv(output_csv, index=False)
    print(f"Fuzzy categories added and saved to: {output_csv}")

    # Plot membership functions for visualization
    plt.figure(figsize=(8, 5))
    plt.plot(x_chance, low, label='Low', color='red')
    plt.plot(x_chance, medium, label='Medium', color='orange')
    plt.plot(x_chance, high, label='High', color='green')
    plt.title("Fuzzy Membership Functions for Admission Chance")
    plt.xlabel("Admission Chance (%)")
    plt.ylabel("Membership Degree")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("fuzzy_membership_plot.png")
    plt.close()
    print("Membership function plot saved as: fuzzy_membership_plot.png")


if __name__ == "__main__":
    print("Applying fuzzy logic classification on admission chances...")
    apply_fuzzy_categories()
    print("Fuzzy logic categorization completed successfully.")
