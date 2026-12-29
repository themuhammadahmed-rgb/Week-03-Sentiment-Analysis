import streamlit as st
import joblib

# Configure application
st.set_page_config(
    page_title="Sentiment Analysis System",
    page_icon="📊",
    layout="centered"
)

# Application title
st.title("AI-Powered Sentiment Analysis")

# Description
st.write(
    "Enter a product review below to analyze "
    "whether its sentiment is positive or negative."
)


# Load the trained Logistic Regression model
model = joblib.load("models/sentiment_model.pkl")

# Load the TF-IDF vectorizer
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

st.success("Machine learning model loaded successfully!")


# Review input
review = st.text_area(
    "Enter your product review:",
    placeholder="Example: I absolutely love this product!",
    height=150
)


# Analyze button
if st.button("Analyze Sentiment"):

    if review.strip() == "":
        st.warning("Please enter a review first.")

    else:
        # Convert review into TF-IDF features
        review_vector = vectorizer.transform([review])

        # Predict sentiment
        prediction = model.predict(review_vector)

        # Get prediction probabilities
        probabilities = model.predict_proba(review_vector)

        # Get confidence of predicted class
        confidence = max(probabilities[0]) * 100

        # Display result
        if prediction[0] == "positive":
            st.success("😊 Positive Sentiment Detected!")
        else:
            st.error("😞 Negative Sentiment Detected!")

        st.write(f"Prediction Confidence: {confidence:.2f}%")
