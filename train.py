import pandas as pd
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import pickle

nltk.download('stopwords')

# --- Step 1: Load and preprocess data ---

def preprocess(text):
    stop_words = set(stopwords.words('english'))
    tokens = text.lower().split()
    filtered_tokens = [word for word in tokens if word not in stop_words]
    return " ".join(filtered_tokens)

# Load data from CSV
data = pd.read_csv('intents.csv', encoding='ISO-8859-1')  # or 'latin1'


# Drop rows where either message or intent is missing
data = data.dropna(subset=['message', 'intent'])

texts = data['message'].apply(preprocess).tolist()
labels = data['intent'].tolist()


# --- Step 2: Vectorize text data ---

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(texts)

# --- Step 3: Split into train and test ---

X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.2, random_state=42)

# --- Step 4: Train Logistic Regression model ---

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# --- Step 5: Test model accuracy ---

accuracy = model.score(X_test, y_test)
print(f"Model accuracy: {accuracy * 100:.2f}%")

# --- Step 6: Predict some sample messages ---

test_messages = [
    "I want to sell something",
    "Where is my order?",
    "Can I get a refund?",
    "Hi there",
    "Thanks for your help"
]

test_cleaned = [preprocess(msg) for msg in test_messages]
test_features = vectorizer.transform(test_cleaned)
predictions = model.predict(test_features)

for msg, pred in zip(test_messages, predictions):
    print(f"User: {msg} → Predicted intent: {pred}")

# --- Step 7: Save model and vectorizer ---

with open("chatbot_model.pkl", "wb") as model_file:
    pickle.dump(model, model_file)

with open("vectorizer.pkl", "wb") as vec_file:
    pickle.dump(vectorizer, vec_file)

print("Model and vectorizer saved!")
