from flask import Flask, request, jsonify, render_template
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib
import requests
import threading
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# ----------------- Training Data -----------------
train_texts = [
    "hi", "hello", "hey", "good morning",
    "give flower", "hand me the bouquet", "bring flowers",
    "shake hand", "give shake hand", "let's shake hands",
    "show projects", "display department projects",
    "tell me a joke",
    "what is your name", "who are you",
    "thank you", "thanks"
]

train_labels = [
    "GREETING", "GREETING", "GREETING", "GREETING",
    "FLOWER", "FLOWER", "FLOWER",
    "SHAKE_HAND", "SHAKE_HAND", "SHAKE_HAND",
    "PROJECTS", "PROJECTS",
    "JOKE",
    "NAME", "NAME",
    "THANKS", "THANKS"
]

# ----------------- Train ML Model -----------------
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(train_texts)
clf = LogisticRegression()
clf.fit(X, train_labels)

# Save trained model (optional)
joblib.dump(vectorizer, "vectorizer.pkl")
joblib.dump(clf, "classifier.pkl")

# ----------------- ESP IP -----------------
ESP_IP = "http://192.168.1.76"  # Replace with your ESP IP

# ----------------- Intent Responses -----------------
intent_responses = {
    "GREETING": "Hello sir, welcome to our college!",
    "FLOWER": "Yes sir, giving flower bouquet now.",
    "SHAKE_HAND": "Of course sir, nice to meet you! Let's shake hands.",
    "PROJECTS": "Sure sir, displaying department projects.",
    "JOKE": "Why did the scarecrow win an award? Because he was outstanding in his field!",
    "NAME": "My name is Chitti, your college robot assistant.",
    "THANKS": "You're welcome! Happy to help."
}

# ----------------- ESP Control Function -----------------
def control_esp(endpoint):
    try:
        requests.get(f"{ESP_IP}/{endpoint}", timeout=3)
    except Exception as e:
        print("ESP error:", e)

# ----------------- Routes -----------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/get_response", methods=["POST"])
def get_response():
    data = request.json
    user_text = data.get("text", "").lower()
    if not user_text:
        return jsonify({"response": "No input received."})

    try:
        # Predict intent
        X_test = vectorizer.transform([user_text])
        intent = clf.predict(X_test)[0]

        # Trigger ESP actions in a separate thread
        if intent in ["FLOWER", "SHAKE_HAND"]:
            endpoint = "flower" if intent == "FLOWER" else "shake"
            threading.Thread(target=control_esp, args=(endpoint,)).start()

        return jsonify({"response": intent_responses.get(intent, "Sorry, I didn't understand.")})
    except Exception as e:
        print("Error:", e)
        return jsonify({"response": "Server error occurred."})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
