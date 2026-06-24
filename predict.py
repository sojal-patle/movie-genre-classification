import joblib
import re
from nltk.corpus import stopwords

stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

model = joblib.load("genre_model.pkl")
tfidf = joblib.load("tfidf.pkl")

text = input("Enter movie plot: ")

clean = clean_text(text)
vector = tfidf.transform([clean])

pred = model.predict(vector)

print("Predicted Genre:", pred[0])