from flask import Flask, render_template, request, redirect, url_for, session
import pandas as pd
import joblib
import os
from nlp_sentiment_chatbot import chatbot_response

# Initialize Flask app
app = Flask(__name__)
app.secret_key = "smart_ticket_secret"

# Load trained models
priority_model = joblib.load("priority_model.pkl")
admission_model = joblib.load("admission_model.pkl")

# Paths
DATA_FILE = "training_data_with_sentiment.csv"
USERS_FILE = "users.txt"
TICKETS_FILE = "tickets.csv"

# -----------------------------
# HELPER FUNCTIONS
# -----------------------------

def load_tickets():
    if os.path.exists(TICKETS_FILE):
        return pd.read_csv(TICKETS_FILE)
    else:
        return pd.DataFrame(columns=[
            "username", "subject", "description", "priority",
            "admission_chance", "fuzzy_category", "sentiment"
        ])

def save_tickets(df):
    df.to_csv(TICKETS_FILE, index=False)

# -----------------------------
# AUTHENTICATION
# -----------------------------

@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        if os.path.exists(USERS_FILE):
            with open(USERS_FILE, "r") as f:
                users = [line.strip().split(",") for line in f.readlines()]
                for user, pw, role in users:
                    if user == username and pw == password:
                        session["username"] = username
                        session["role"] = role
                        return redirect(url_for("dashboard"))
        return render_template("login.html", error="Invalid credentials.")
    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

# -----------------------------
# DASHBOARD
# -----------------------------

@app.route("/dashboard")
def dashboard():
    if "username" not in session:
        return redirect(url_for("login"))
    return render_template("dashboard.html", username=session["username"], role=session["role"])

# -----------------------------
# CREATE TICKET
# -----------------------------

@app.route("/create_ticket", methods=["GET", "POST"])
def create_ticket():
    if "username" not in session:
        return redirect(url_for("login"))

    if request.method == "POST":
        username = session["username"]
        subject = request.form["subject"]
        description = request.form["description"]

        # Predict priority
        priority = priority_model.predict([description])[0]

        # Predict admission chance
        df_input = pd.DataFrame([{
            "predicted_priority": priority,
            "category": "general",
            "department": "admin",
            "contact": "email",
            "has_attachment": 0,
            "description_length": len(description.split())
        }])
        admission_chance = admission_model.predict_proba(df_input)[0][1] * 100

        # Fuzzy categorization
        if admission_chance < 40:
            fuzzy_category = "Low"
        elif 40 <= admission_chance < 70:
            fuzzy_category = "Medium"
        else:
            fuzzy_category = "High"

        # Sentiment analysis
        from textblob import TextBlob
        polarity = TextBlob(description).sentiment.polarity
        sentiment = "Positive" if polarity > 0.1 else "Negative" if polarity < -0.1 else "Neutral"

        # Save the ticket
        tickets = load_tickets()
        new_ticket = pd.DataFrame([{
            "username": username,
            "subject": subject,
            "description": description,
            "priority": priority,
            "admission_chance": round(admission_chance, 2),
            "fuzzy_category": fuzzy_category,
            "sentiment": sentiment
        }])
        tickets = pd.concat([tickets, new_ticket], ignore_index=True)
        save_tickets(tickets)

        return render_template("ticket_success.html", priority=priority,
                               admission=round(admission_chance, 2),
                               fuzzy=fuzzy_category,
                               sentiment=sentiment)

    return render_template("create_ticket.html")

# -----------------------------
# VIEW TICKETS
# -----------------------------

@app.route("/view_tickets")
def view_tickets():
    if "username" not in session:
        return redirect(url_for("login"))
    tickets = load_tickets()
    user_tickets = tickets[tickets["username"] == session["username"]]
    return render_template("view_tickets.html", tickets=user_tickets.to_dict(orient="records"))

# -----------------------------
# ADMIN - MANAGE TICKETS
# -----------------------------

@app.route("/manage_tickets")
def manage_tickets():
    if "role" not in session or session["role"] != "admin":
        return redirect(url_for("dashboard"))
    tickets = load_tickets()
    return render_template("manage_tickets.html", tickets=tickets.to_dict(orient="records"))

# -----------------------------
# CHATBOT
# -----------------------------

@app.route("/chatbot", methods=["GET", "POST"])
def chatbot():
    response = ""
    if request.method == "POST":
        user_message = request.form["message"]
        response = chatbot_response(user_message)
    return render_template("chatbot.html", response=response)

# -----------------------------
# MAIN
# -----------------------------

if __name__ == "__main__":
    app.run(debug=True)
