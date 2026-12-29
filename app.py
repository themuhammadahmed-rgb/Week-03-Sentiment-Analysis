import streamlit as st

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