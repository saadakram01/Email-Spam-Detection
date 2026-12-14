
import joblib

# Load trained model
model = joblib.load("model/email_spam_model.pkl")

# Load TF-IDF vectorizer
tfidf = joblib.load("model/tfidf_vectorizer.pkl")

print("Email Spam Detector Loaded Successfully!")

# Take email input
subject = input("\nEnter Email Subject: ")

message = input("Enter Email Body: ")

# Combine email
email = "subject " + subject + " email body " + message

# Convert text into numbers
email_tfidf = tfidf.transform([email])

# Predict
prediction = model.predict(email_tfidf)[0]

# Calculate spam probability
probability = model.predict_proba(email_tfidf)[0][1]

# Display result
print("\n--------------------------")

if prediction == 1:
    print("SPAM EMAIL DETECTED!")
else:
    print("NOT SPAM EMAIL!")

print("Spam Probability:", round(probability * 100, 2), "%")

print("--------------------------")
