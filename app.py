
import streamlit as st
import pandas as pd
import joblib

from preprocessing import clean_text


# ==================================
# 1. CONFIGURATION
# ==================================

st.set_page_config(
    page_title="Sentiment Analysis System",
    page_icon="📊",
    layout="centered"
)


# ==================================
# 2. LOAD MODEL AND VECTORIZER
# ==================================

model = joblib.load("models/sentiment_model.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")


# ==================================
# 3. APPLICATION TITLE
# ==================================

st.title("AI-Powered Sentiment Analysis")

st.write(
    "Analyze product reviews using machine learning. "
    "Predict whether reviews express positive or negative sentiment."
)

st.success("Machine learning model loaded successfully!")


# ==================================
# 4. SINGLE REVIEW ANALYSIS
# ==================================

st.header("Single Review Analysis")

review = st.text_area(
    "Enter your product review:",
    placeholder="Example: I absolutely love this product!",
    height=150
)

if st.button("Analyze Sentiment"):

    if review.strip() == "":
        st.warning("Please enter a review first.")

    else:
        # Clean the review
        cleaned_review = clean_text(review)

        if cleaned_review == "":
            st.warning("Please enter a meaningful review.")

        else:
            # Convert review into TF-IDF features
            review_vector = vectorizer.transform([cleaned_review])

            # Predict sentiment
            prediction = model.predict(review_vector)

            # Get prediction probabilities
            probabilities = model.predict_proba(review_vector)

            # Calculate confidence
            confidence = max(probabilities[0]) * 100

            # Display prediction
            if prediction[0] == "positive":
                st.success("😊 Positive Sentiment Detected!")
            else:
                st.error("😞 Negative Sentiment Detected!")

            st.write(
                f"**Prediction Confidence: {confidence:.2f}%**"
            )

            # Display probability breakdown
            st.subheader("Sentiment Probability Breakdown")

            for label, probability in zip(
                model.classes_,
                probabilities[0]
            ):
                st.write(
                    f"{label.capitalize()}: {probability * 100:.2f}%"
                )

                st.progress(float(probability))


# ==================================
# 5. BATCH SENTIMENT ANALYSIS
# ==================================

st.divider()

st.header("Batch Sentiment Analysis")

st.write("Enter multiple reviews, one review per line.")

batch_input = st.text_area(
    "Enter multiple product reviews:",
    placeholder=(
        "Amazing product! Love it.\n"
        "Terrible quality. Very disappointing.\n"
        "Works perfectly!"
    ),
    height=180
)

if st.button("Analyze All Reviews"):

    # Split input into individual reviews
    batch_reviews = [
        text.strip()
        for text in batch_input.splitlines()
        if text.strip()
    ]

    if not batch_reviews:
        st.warning("Please enter at least one review.")

    else:
        # Clean all reviews
        cleaned_batch_reviews = [
            clean_text(text) for text in batch_reviews
        ]

        # Remove reviews that become empty after cleaning
        valid_reviews = [
            (original, cleaned)
            for original, cleaned in zip(
                batch_reviews,
                cleaned_batch_reviews
            )
            if cleaned
        ]

        if not valid_reviews:
            st.warning("Please enter meaningful reviews.")

        else:
            original_reviews = [
                item[0] for item in valid_reviews
            ]

            cleaned_reviews = [
                item[1] for item in valid_reviews
            ]

            # Convert reviews into TF-IDF features
            batch_vectors = vectorizer.transform(cleaned_reviews)

            # Predict sentiments
            batch_predictions = model.predict(batch_vectors)

            # Get prediction probabilities
            batch_probabilities = model.predict_proba(batch_vectors)

            # Calculate confidence
            batch_confidence = (
                batch_probabilities.max(axis=1) * 100
            )

            # Create results DataFrame
            results_df = pd.DataFrame({
                "Review": original_reviews,
                "Predicted Sentiment": batch_predictions,
                "Confidence (%)": batch_confidence.round(2)
            })

            # Display results
            st.subheader("Batch Analysis Results")

            st.dataframe(
                results_df,
                use_container_width=True
            )

            # ==================================
            # 6. SENTIMENT SUMMARY
            # ==================================

            st.subheader("Sentiment Summary")

            sentiment_counts = (
                results_df["Predicted Sentiment"].value_counts()
            )

            positive_count = sentiment_counts.get("positive", 0)
            negative_count = sentiment_counts.get("negative", 0)

            col1, col2 = st.columns(2)

            with col1:
                st.metric("Positive Reviews", positive_count)

            with col2:
                st.metric("Negative Reviews", negative_count)

            # ==================================
            # 7. SENTIMENT DISTRIBUTION CHART
            # ==================================

            st.subheader("Sentiment Distribution")

            chart_data = pd.DataFrame({
                "Sentiment": ["Positive", "Negative"],
                "Number of Reviews": [
                    positive_count,
                    negative_count
                ]
            })

            st.bar_chart(
                chart_data.set_index("Sentiment")
            )


# ==================================
# 8. FOOTER
# ==================================

st.divider()

st.caption(
    "AI-Powered Sentiment Analysis System | "
    "Built with Python, Scikit-learn and Streamlit"
)
