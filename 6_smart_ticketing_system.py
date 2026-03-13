import pandas as pd
import joblib
import os
import numpy as np
from transformers import pipeline
import skfuzzy as fuzz

# -----------------------------
# MODEL & FILE SETUP
# -----------------------------
PRIORITY_MODEL_FILE = "priority_model.pkl"
ADMISSION_MODEL_FILE = "admission_model.pkl"
TRAINING_DATA_FILE = "training_data_with_fuzzy_sets.csv"
TICKETS_FILE = "tickets.csv"

# Load models
priority_model = joblib.load(PRIORITY_MODEL_FILE)
admission_model = joblib.load(ADMISSION_MODEL_FILE)

# Load training data to get feature columns
training_data = pd.read_csv(TRAINING_DATA_FILE)
feature_columns = [
    col for col in training_data.columns 
    if col not in ["admission_chance", "label", "target", "text", "text_cleaned"]
]

# Load Hugging Face Sentiment Model
print("Loading sentiment model (first time may take a minute)...")
sentiment_analyzer = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")


# -----------------------------
# FUNCTIONS
# -----------------------------

def fuzzy_category(admission_chance):
    """Better fuzzy classification for admission chance."""
    x = np.arange(0, 101, 1)
    low = fuzz.trimf(x, [0, 0, 40])
    medium = fuzz.trimf(x, [30, 60, 80])
    high = fuzz.trimf(x, [70, 100, 100])

    l = fuzz.interp_membership(x, low, admission_chance)
    m = fuzz.interp_membership(x, medium, admission_chance)
    h = fuzz.interp_membership(x, high, admission_chance)

    memberships = {"Low": l, "Medium": m, "High": h}
    return max(memberships, key=memberships.get)


def get_sentiment(text):
    """Use Transformer model for accurate sentiment detection."""
    if not text or not text.strip():
        return "Neutral"

    result = sentiment_analyzer(text[:512])[0]
    label = result["label"]
    score = result["score"]

    if "NEG" in label:
        return f"Negative ({round(score * 100, 1)}%)"
    elif "POS" in label:
        return f"Positive ({round(score * 100, 1)}%)"
    else:
        return f"Neutral ({round(score * 100, 1)}%)"


def chatbot_response(message):
    """Simple rule-based chatbot for user assistance."""
    msg = message.lower()
    if "admission" in msg:
        return "You can check your admission chance after submitting a ticket."
    elif "priority" in msg:
        return "Ticket priority is predicted automatically using AI."
    elif "contact" in msg or "support" in msg:
        return "You can contact support through the helpdesk email or phone."
    elif "thank" in msg:
        return "You're welcome! Always happy to help."
    elif "help" in msg:
        return "Sure! Ask me about admission, ticket status, or general support."
    else:
        return "I'm not sure about that, please try rephrasing your question."


def load_tickets():
    """Load saved tickets."""
    if os.path.exists(TICKETS_FILE):
        return pd.read_csv(TICKETS_FILE)
    return pd.DataFrame(columns=[
        "username", "subject", "description", "priority",
        "admission_chance", "fuzzy_category", "sentiment"
    ])


def save_tickets(df):
    """Save tickets to file."""
    df.to_csv(TICKETS_FILE, index=False)


def predict_admission_chance(priority, description):
    """Predict admission chance using trained logistic regression model."""
    features = pd.DataFrame(columns=feature_columns)
    for col in feature_columns:
        if col == "predicted_priority":
            features[col] = [priority]
        elif col == "description_length":
            features[col] = [len(description.split())]
        else:
            features[col] = [0]  # default filler
    return admission_model.predict_proba(features)[0][1] * 100


# -----------------------------
# CORE FUNCTIONS
# -----------------------------

def create_ticket(username):
    print("\n--- Create New Ticket ---")
    subject = input("Enter subject: ")
    description = input("Enter description: ")

    # Priority prediction
    priority = priority_model.predict([description])[0]

    # Admission prediction
    admission_chance = predict_admission_chance(priority, description)

    # Fuzzy category
    category = fuzzy_category(admission_chance)

    # Sentiment
    sentiment = get_sentiment(description)

    # Save ticket
    tickets = load_tickets()
    new_ticket = pd.DataFrame([{
        "username": username,
        "subject": subject,
        "description": description,
        "priority": priority,
        "admission_chance": round(admission_chance, 2),
        "fuzzy_category": category,
        "sentiment": sentiment
    }])
    tickets = pd.concat([tickets, new_ticket], ignore_index=True)
    save_tickets(tickets)

    print("\nTicket Created Successfully ✅")
    print(f"Priority: {priority}")
    print(f"Admission Chance: {round(admission_chance, 2)}%")
    print(f"Category: {category}")
    print(f"Sentiment: {sentiment}\n")


def view_tickets(username):
    tickets = load_tickets()
    user_tickets = tickets[tickets["username"] == username]
    if user_tickets.empty:
        print("\nNo tickets found.\n")
    else:
        print(f"\n--- {username}'s Tickets ---")
        print(user_tickets[["subject", "priority", "admission_chance", "fuzzy_category", "sentiment"]])
        print("\n")


def admin_view():
    tickets = load_tickets()
    if tickets.empty:
        print("\nNo tickets available yet.\n")
    else:
        print("\n--- All Tickets ---")
        print(tickets[["username", "subject", "priority", "admission_chance", "fuzzy_category", "sentiment"]])
        print("\n")


def chatbot_menu():
    print("\n--- Smart Assistant ---")
    while True:
        msg = input("You: ")
        if msg.lower() in ["exit", "quit"]:
            break
        print("Bot:", chatbot_response(msg))


# -----------------------------
# MAIN APP LOGIC
# -----------------------------
def main():
    print("\n=== SMART TICKETING SYSTEM (AI + NLP + FUZZY LOGIC) ===")
    users = {"admin": "admin123", "kaushal": "1234"}
    roles = {"admin": "admin", "kaushal": "user"}

    username = input("Enter username: ")
    password = input("Enter password: ")

    if username in users and users[username] == password:
        role = roles[username]
        print(f"\nWelcome, {username}! You are logged in as {role.upper()}.\n")

        while True:
            if role == "admin":
                print("1. View All Tickets")
                print("2. Chatbot")
                print("3. Exit")
                choice = input("Enter your choice: ")

                if choice == "1":
                    admin_view()
                elif choice == "2":
                    chatbot_menu()
                elif choice == "3":
                    print("Exiting system...")
                    break
                else:
                    print("Invalid choice, try again.")

            else:
                print("1. Create Ticket")
                print("2. View My Tickets")
                print("3. Chatbot")
                print("4. Exit")
                choice = input("Enter your choice: ")

                if choice == "1":
                    create_ticket(username)
                elif choice == "2":
                    view_tickets(username)
                elif choice == "3":
                    chatbot_menu()
                elif choice == "4":
                    print("Exiting system...")
                    break
                else:
                    print("Invalid choice, try again.")
    else:
        print("Invalid username or password.\n")


# -----------------------------
# RUN PROGRAM
# -----------------------------
if __name__ == "__main__":
    main()
