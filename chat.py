import pickle
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords')

# Load saved model and vectorizer
with open("chatbot_model.pkl", "rb") as model_file:
    model = pickle.load(model_file)

with open("vectorizer.pkl", "rb") as vec_file:
    vectorizer = pickle.load(vec_file)

# Define the same preprocess function used during training
def preprocess(text):
    stop_words = set(stopwords.words('english'))
    tokens = text.lower().split()
    filtered_tokens = [word for word in tokens if word not in stop_words]
    return " ".join(filtered_tokens)

# Intent to response mapping (manually define)
responses = {
    "greetings": "Hello! How can I help you today?",
    "order_status": "Please provide your order ID to check the status.",
    "refund_policy": "You can request a refund within 7 days of delivery.",
    "how_to_sell": "You can list your items by clicking the 'Sell' button on our homepage.",
    "thank_you": "You're welcome! Let me know if you need anything else.",
    "request": "Sure! Please provide more details about your request.",
    "complaint": "We're sorry for the inconvenience. Please share more details so we can assist you better.",
     "refund_steps": (
        "To request a refund, follow these steps:\n"
        "1. Go to 'My Orders' on our website/app.\n"
        "2. Select the order you want to refund.\n"
        "3. Click 'Request Refund' button.\n"
        "4. Provide your order ID and reason for refund.\n"
        "5. Submit the request and wait for confirmation."
    ),
    "how_to_buy": "You can buy products by browsing our catalog and clicking the 'Add to Cart' button. Then proceed to checkout to complete your purchase.",
    "unknown": "Sorry, I didn't understand that. Can you rephrase?"
}

# Chat loop
print("🤖 Chatbot is ready! Type 'quit' to exit.\n")

while True:
    user_input = input("You: ")

    if user_input.lower() == 'quit':
        print("Chatbot: Goodbye!")
        break

    cleaned = preprocess(user_input)
    features = vectorizer.transform([cleaned])
    prediction = model.predict(features)[0]

    reply = responses.get(prediction, responses["unknown"])
    print("Chatbot:", reply)
