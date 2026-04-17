from flask import Flask, render_template, request, session, redirect, url_for
import pickle
import nltk
from nltk.corpus import stopwords
from datetime import timedelta


# Download stopwords (only once)
nltk.download('stopwords')

app = Flask(__name__)
app.secret_key = "supersecret"  # Replace with a secure key
app.permanent_session_lifetime = timedelta(minutes=30)

# Load trained model and vectorizer
with open('chatbot_model.pkl', 'rb') as model_file:
    model = pickle.load(model_file)

with open('vectorizer.pkl', 'rb') as vec_file:
    vectorizer = pickle.load(vec_file)

# Text preprocessing
def preprocess(text):
    stop_words = set(stopwords.words('english'))
    tokens = text.lower().split()
    filtered = [word for word in tokens if word not in stop_words]
    return " ".join(filtered)

# Predefined responses
responses = {
    "greetings": "Hello! How can I help you today?",
    "order_status": "Please provide your order ID to check the status.",
    "refund_policy": "You can request a refund within 7 days of delivery.",
    "refund_steps": "To request a refund:\n1. Go to 'My Orders'\n2. Select the order\n3. Click 'Request Refund'\n4. Provide order ID and reason\n5. Submit.",
    "how_to_sell": "Click the 'Sell' button on our homepage and list your items.",
    "request": "Sure! Please provide more details about your request.",
    "complaint": "We're sorry for the inconvenience. Please tell us more about the issue.",
    "buy": "Browse the catalog, click 'Add to Cart', and proceed to checkout to complete your purchase.",
    "thank_you": "You're welcome! Let me know if you need anything else.",
    "unknown": "Sorry, I didn't understand that. Can you rephrase?"
}


@app.route("/", methods=["GET", "POST"])
def index():
    # Clear chat on fresh page load (not refresh)
    if request.method == "GET" and not request.referrer:
        session.clear()
    
    # Initialize empty chat history if it doesn't exist
    if 'chat_history' not in session:
        session['chat_history'] = []
    
    # Handle POST request (user message)
    if request.method == "POST":
        user_input = request.form["user_input"].strip()
        
        # Only process non-empty messages
        if user_input:
            clean_input = preprocess(user_input)
            features = vectorizer.transform([clean_input])

            # Predict intent
            prediction = model.predict(features)[0]
            session['last_intent'] = prediction

            # Generate response
            bot_response = generate_response(prediction, user_input)
            
            # Add to chat history (limit to last 20 messages)
            session['chat_history'].append({"user": user_input, "bot": bot_response})
            session['chat_history'] = session['chat_history'][-20:]  # Prevent memory issues
            
            # Force session to save
            session.modified = True
            
            # Redirect to avoid form resubmission on refresh
            return redirect(url_for('index'))
    
    return render_template("index.html", chat_history=session.get('chat_history', []))

def generate_response(prediction, user_input):
    """Helper function to generate bot responses"""
    # Handle short unknown follow-up
    if prediction == "unknown" and len(user_input.split()) <= 3:
        last_intent = session.get("last_intent", "unknown")
        if last_intent == "order_status" and user_input.isdigit():
            return f"Checking status for order ID {user_input}..."
        elif last_intent == "refund_policy" and "how" in user_input.lower():
            return responses.get("refund_steps")
    
    return responses.get(prediction, responses["unknown"])


if __name__ == "__main__":
    app.run(debug=True)
