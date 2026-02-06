import pandas as pd
import numpy as np
import re
import nltk
import matplotlib.pyplot as plt
import seaborn as sns

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from sklearn.naive_bayes import MultinomialNB, GaussianNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc
)

nltk.download("stopwords")
from google.colab import files
uploaded=files.upload()

filename=list(uploaded.keys())[0]

df = pd.read_csv(filename)

print("Dataset Shape:", df.shape)
print(df.head())

# ==========================
# 2. Encode Labels (ham=0, spam=1)
# ==========================
df["Category"] = df["Category"].map({"ham": 0, "spam": 1})

print("\nLabel Distribution:\n", df["Category"].value_counts())

# ==========================
# 3. Text Cleaning
# ==========================
stemmer = PorterStemmer()
stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z]", " ", text)   # remove numbers/symbols
    words = text.split()
    words = [stemmer.stem(w) for w in words if w not in stop_words]
    return " ".join(words)

df["clean_message"] = df["Message"].apply(clean_text)

print("\nCleaned Sample:\n", df[["Message", "clean_message"]].head())

# ==========================
# 4. Train-Test Split
# ==========================
X = df["clean_message"]
y = df["Category"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ==========================
# 5. Feature Extraction
# ==========================
# Bag of Words
bow = CountVectorizer(max_features=3000)
X_train_bow = bow.fit_transform(X_train).toarray()
X_test_bow = bow.transform(X_test).toarray()

# TF-IDF
tfidf = TfidfVectorizer(max_features=3000)
X_train_tfidf = tfidf.fit_transform(X_train).toarray()
X_test_tfidf = tfidf.transform(X_test).toarray()

# ==========================
# 6. Train Models
# ==========================
# Multinomial NB
mnb_bow = MultinomialNB()
mnb_bow.fit(X_train_bow, y_train)

mnb_tfidf = MultinomialNB()
mnb_tfidf.fit(X_train_tfidf, y_train)

# Gaussian NB
gnb_bow = GaussianNB()
gnb_bow.fit(X_train_bow, y_train)

gnb_tfidf = GaussianNB()
gnb_tfidf.fit(X_train_tfidf, y_train)

# ==========================
# 7. Evaluation Function
# ==========================
def evaluate_model(model, X_test, y_test, name):
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print(f"\n========== {name} ==========")
    print("Accuracy :", acc)
    print("Precision:", prec)
    print("Recall   :", rec)
    print("F1-score :", f1)

    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

    return acc, prec, rec, f1

# ==========================
# 8. Evaluate All Models
# ==========================
results = {}

results["MultinomialNB + BOW"] = evaluate_model(mnb_bow, X_test_bow, y_test, "MultinomialNB + BOW")
results["MultinomialNB + TF-IDF"] = evaluate_model(mnb_tfidf, X_test_tfidf, y_test, "MultinomialNB + TF-IDF")

results["GaussianNB + BOW"] = evaluate_model(gnb_bow, X_test_bow, y_test, "GaussianNB + BOW")
results["GaussianNB + TF-IDF"] = evaluate_model(gnb_tfidf, X_test_tfidf, y_test, "GaussianNB + TF-IDF")

# ==========================
# 9. Comparison Table
# ==========================
comparison_df = pd.DataFrame(results, index=["Accuracy", "Precision", "Recall", "F1-score"]).T
print("\n📌 Final Comparison Table:\n")
print(comparison_df)

# ==========================
# 10. ROC Curve (Best Model: MultinomialNB + TF-IDF)
# ==========================
best_model = mnb_tfidf
y_probs = best_model.predict_proba(X_test_tfidf)[:, 1]

fpr, tpr, _ = roc_curve(y_test, y_probs)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6,5))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - MultinomialNB + TF-IDF")
plt.legend()
plt.show()

# ==========================
# 11. Test on Unseen Messages
# ==========================
new_messages = [
    "Congratulations! You have won a free gift card worth 5000. Click now!",
    "Hi bro, are you coming to college tomorrow?",
    "URGENT! Your account is suspended. Verify your details immediately."
]

new_clean = [clean_text(msg) for msg in new_messages]
new_features = tfidf.transform(new_clean).toarray()

predictions = best_model.predict(new_features)

print("\n📌 Predictions on Unseen Messages:\n")
for msg, pred in zip(new_messages, predictions):
    print("Message:", msg)
    print("Prediction:", "SPAM 🚫" if pred == 1 else "HAM ✅")
    print("-" * 60)
