
import streamlit as st
import joblib

# STEP 1: Load ML Model
model = joblib.load("model/email_spam_model.pkl")

# STEP 2: Load TF-IDF Vectorizer
tfidf = joblib.load("model/tfidf_vectorizer.pkl")

# STEP 3: Page Configuration
st.set_page_config(
    page_title="Email Spam Detector",
    page_icon="📧",
    layout="centered"
)

# Page Configuration
st.set_page_config(
    page_title="Email Spam Detector",
    page_icon="📧",
    layout="centered"
)

# Initialize Dashboard Statistics

if "total_emails" not in st.session_state:
    st.session_state.total_emails = 0

if "spam_count" not in st.session_state:
    st.session_state.spam_count = 0

if "ham_count" not in st.session_state:
    st.session_state.ham_count = 0

if "history" not in st.session_state:
    st.session_state.history = []

# Website Heading
st.title("📧 Email Spam Detector")


st.write(
    "Machine Learning Based Email Classification System"
)

st.divider()

# STEP 5: Email Subject Input
subject = st.text_input(
    "Enter Email Subject",
    placeholder="Enter your email subject..."
)

# STEP 6: Email Body Input
message = st.text_area(
    "Enter Email Body",
    placeholder="Paste your complete email here...",
    height=200
)

# STEP 7: Analyze Button

# STEP 7: Analyze Button

if st.button("Analyze Email", use_container_width=True):

    if not subject.strip() and not message.strip():

        st.warning("Please enter an email first!")

    else:

        # Combine Subject and Body
        email = (
            "subject " + subject +
            " email body " + message
        )

        # Convert Text into TF-IDF
        email_tfidf = tfidf.transform([email])

        # Predict Email
        prediction = model.predict(email_tfidf)[0]

        # Calculate Probability
        probability = model.predict_proba(email_tfidf)[0][1]

        # Update Dashboard Statistics
        st.session_state.total_emails += 1

        if prediction == 1:
            st.session_state.spam_count += 1
        else:
            st.session_state.ham_count += 1

        # Save Prediction History
        st.session_state.history.append({
            "Subject": subject,
            "Prediction": "Spam" if prediction == 1 else "Not Spam"
        })

        # Display Result
        st.divider()

        if prediction == 1:

            st.error("🚨 SPAM EMAIL DETECTED!")

            st.write("This email has been classified as Spam.")

        else:

            st.success("✅ NOT SPAM!")

            st.write("This email has been classified as Not Spam.")

        # Display Spam Probability
        st.subheader("Spam Probability")

        st.progress(float(probability))

        st.write(f"{probability * 100:.2f}%")

        st.caption(
            "Model probability is an estimate, not a guarantee of safety."
        )


# STEP 8: Dashboard Statistics

st.divider()

st.header("📊 Email Analysis Dashboard")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Total Emails Analyzed",
        st.session_state.total_emails
    )

with col2:
    st.metric(
        "Spam Emails",
        st.session_state.spam_count
    )

with col3:
    st.metric(
        "Not Spam Emails",
        st.session_state.ham_count
    )


# STEP 9: Prediction History

st.subheader("📋 Prediction History")

if st.session_state.history:

    st.dataframe(
        st.session_state.history,
        use_container_width=True
    )

else:

    st.info("No emails analyzed yet.")

st.caption(
    "Developed using Python, NLP, TF-IDF and Logistic Regression."
)
