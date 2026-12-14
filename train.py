
import pandas as pd

# Load dataset

df = pd.read_csv(
    "enron_spam_data.csv",
    encoding="latin-1"
)


# Display first 5 rows
print("First 5 Emails:")
print(df.head())

# Display dataset columns
print("\nDataset Columns:")
print(df.columns.tolist())

# Dataset information
print("\nDataset Information:")
print(df.info())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check spam and ham count
print("\nSpam and Ham Count:")
print(df["Spam/Ham"].value_counts())


import pandas as pd

# 1. Load dataset
df = pd.read_csv(
    "enron_spam_data.csv",
    encoding="latin-1"
)

print("Original Dataset:", df.shape)

# 2. Remove missing labels
df = df.dropna(subset=["Spam/Ham"])

# 3. Handle missing subject and message
df["Subject"] = df["Subject"].fillna("")
df["Message"] = df["Message"].fillna("")

# 4. Clean labels
df["Spam/Ham"] = (
    df["Spam/Ham"]
    .astype(str)
    .str.lower()
    .str.strip()
)

# 5. Keep only spam and ham
df = df[df["Spam/Ham"].isin(["spam", "ham"])]

# 6. Combine subject and message
df["email_text"] = (
    df["Subject"].astype(str) + " " +
    df["Message"].astype(str)
)

# 7. Remove empty emails
df = df[df["email_text"].str.strip() != ""]

# 8. Remove duplicate emails
df = df.drop_duplicates(subset=["email_text"])

# 9. Convert labels into numbers
df["label"] = df["Spam/Ham"].map({
    "ham": 0,
    "spam": 1
})

# 10. Display results
print("\nCleaned Dataset:", df.shape)

print("\nSpam and Ham Count:")
print(df["Spam/Ham"].value_counts())

print("\nFirst 5 Cleaned Emails:")
print(df[["email_text", "label"]].head())

print("\nData Cleaning Completed!")

# STEP 7: Select Features and Target

X = df["email_text"]

y = df["label"]

print("\nFeatures and Target Selected!")

print("Total Emails:", len(X))

print("Total Labels:", len(y))

# STEP 8: Split Dataset

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nData Split Completed!")

print("Training Emails:", len(X_train))

print("Testing Emails:", len(X_test))
# STEP 9: TF-IDF Vectorization

from sklearn.feature_extraction.text import TfidfVectorizer

tfidf = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    max_features=10000,
    ngram_range=(1, 2)
)

X_train_tfidf = tfidf.fit_transform(X_train)

X_test_tfidf = tfidf.transform(X_test)

print("\nTF-IDF Vectorization Completed!")

print("Training Data Shape:", X_train_tfidf.shape)

print("Testing Data Shape:", X_test_tfidf.shape)

# STEP 10: Train Machine Learning Model

from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000)

model.fit(X_train_tfidf, y_train)

print("\nModel Training Completed Successfully!")
# STEP 11: Model Evaluation

from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

y_pred = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:")
print(accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
# STEP 12: Save Trained Model

import os
import joblib

os.makedirs("model", exist_ok=True)

joblib.dump(model, "model/email_spam_model.pkl")

joblib.dump(tfidf, "model/tfidf_vectorizer.pkl")

print("\nModel Saved Successfully!")
