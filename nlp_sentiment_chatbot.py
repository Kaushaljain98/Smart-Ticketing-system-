import pandas as pd
from textblob import TextBlob

# --------------------------
# SENTIMENT ANALYSIS SECTION
# --------------------------

def get_sentiment(text):
    """
    Analyzes sentiment of text using TextBlob.
    Returns: Positive, Negative, or Neutral.
    """
    if not isinstance(text, str) or text.strip() == "":
        return "Neutral"
    
    polarity = TextBlob(text).sentiment.polarity

    if polarity > 0.1:
        return "Positive"
    elif polarity < -0.1:
        return "Negative"
    else:
        return "Neutral"


def add_sentiment(input_file="training_data_with_fuzzy_sets.csv",
                  output_file="training_data_with_sentiment.csv"):
    """
    Reads the dataset, performs sentiment analysis,
    and saves a new file with a 'sentiment' column.
    """
    print(f"Loading dataset: {input_file}")
    df = pd.read_csv(input_file)

    if "text_cleaned" not in df.columns:
        raise ValueError("The dataset must have a 'text_cleaned' column from preprocessing.")

    print("Performing sentiment analysis on ticket text...")
    df["sentiment"] = df["text_cleaned"].apply(get_sentiment)

    df.to_csv(output_file, index=False)
    print(f"Sentiment column added. File saved as: {output_file}")
    return df


# --------------------------
# CHATBOT SECTION
# --------------------------

def chatbot_response(user_input):
    """
    A simple rule-based chatbot that responds to basic user queries.
    """
    user_input = user_input.lower()

    if "admission" in user_input:
        return "You can check your admission chance on the dashboard or raise a new ticket for details."
    elif "priority" in user_input:
        return "Ticket priority is predicted automatically using our AI model."
    elif "contact" in user_input or "support" in user_input:
        return "You can contact support through the 'Help' section or by raising a new ticket."
    elif "thank" in user_input:
        return "You're welcome! I'm always here to assist you."
    elif "help" in user_input:
        return "Sure, please tell me what you need help with — admission, ticket, or support?"
    else:
        return "I'm not sure about that. You can refer to the knowledge base or create a ticket for assistance."


# --------------------------
# MAIN EXECUTION
# --------------------------

if __name__ == "__main__":
    print("Running Sentiment Analysis and Chatbot Module...")

    # 1. Add sentiment analysis to dataset
    add_sentiment(
        input_file="training_data_with_fuzzy_sets.csv",
        output_file="training_data_with_sentiment.csv"
    )

    # 2. Test chatbot responses
    print("\nChatbot Test Conversation:")
    user_messages = [
        "How can I check my admission?",
        "I need help with ticket priority",
        "Thank you",
        "How to contact support?",
        "What can you do?"
    ]

    for msg in user_messages:
        print(f"User: {msg}")
        print(f"Bot: {chatbot_response(msg)}\n")

    print("Module executed successfully.")
