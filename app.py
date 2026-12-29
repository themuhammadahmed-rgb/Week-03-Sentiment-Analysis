import pandas as pd
import streamlit as st
import joblib

# ----------------------------------
# 1. Configure application
# ----------------------------------

st.set_page_config(
    page_title="Sentiment Analysis System",
    page_icon="📊",
    layout="centered"
)

# ----------------------------------
# 2. Application title
# ----------------------------------

st.title("AI-Powered Sentiment Analysis")

st.write(
    "Enter a product review below to analyze "
    "whether its sentiment is positive or negative."
)

# ----------------------------------
# 3. Load trained model and vectorizer
# ----------------------------------

model = joblib.load("models/sentiment_model.pkl")

vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

st.success("Machine learning model loaded successfully!")

# ----------------------------------
# 4. Review input
# ----------------------------------

review = st.text_area(
    "Enter your product review:",
    placeholder="Example: I absolutely love this product!",
    height=150
)

# ----------------------------------
# 5. Analyze sentiment
# ----------------------------------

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

        # Calculate prediction confidence
        confidence = max(probabilities[0]) * 100

        # ----------------------------------
        # 6. Display prediction
        # ----------------------------------

        if prediction[0] == "positive":
            st.success("😊 Positive Sentiment Detected!")

        else:
            st.error("😞 Negative Sentiment Detected!")

        st.write(
            f"**Prediction Confidence: {confidence:.2f}%**"
        )

        # ----------------------------------
        # 7. Display probability breakdown
        # ----------------------------------

        st.subheader("Sentiment Probability Breakdown")

        class_labels = model.classes_

        for label, probability in zip(
            class_labels,
            probabilities[0]
        ):

            st.write(
                f"{label.capitalize()}: {probability * 100:.2f}%"
            )

            st.progress(float(probability))


# ----------------------------------
# 8. Batch Sentiment Analysis
# ----------------------------------

st.divider()

st.header("Batch Sentiment Analysis")

st.write("Enter multiple reviews, one review per line.")

batch_input = st.text_area(
    "Enter multiple product reviews:",
    placeholder="Amazing product! Love it.\nTerrible quality. Very disappointing.\nWorks perfectly!",
    height=180
)

if st.button("Analyze All Reviews"):

    # Split input into individual reviews
    batch_reviews = [
        review.strip()
        for review in batch_input.splitlines()
        if review.strip()
    ]

    if not batch_reviews:
        st.warning("Please enter at least one review.")

    else:
        # Convert reviews into TF-IDF features
        batch_vectors = vectorizer.transform(batch_reviews)

        # Predict sentiments
        batch_predictions = model.predict(batch_vectors)

        # Get prediction probabilities
        batch_probabilities = model.predict_proba(batch_vectors)

        # Calculate confidence
        batch_confidence = batch_probabilities.max(axis=1) * 100

        # Create results table
        results_df = pd.DataFrame({
            "Review": batch_reviews,
            "Predicted Sentiment": batch_predictions,
            "Confidence (%)": batch_confidence.round(2)
        })

        st.subheader("Batch Analysis Results")

        st.dataframe(results_df, use_container_width=True)

        # Display sentiment counts
        st.subheader("Sentiment Summary")

        sentiment_counts = results_df[
            "Predicted Sentiment"
        ].value_counts()

        st.write("Positive reviews:", sentiment_counts.get("positive", 0))
        st.write("Negative reviews:", sentiment_counts.get("negative", 0))
