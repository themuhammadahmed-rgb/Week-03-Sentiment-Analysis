
import string
from nltk.corpus import stopwords

# Load English stopwords
stop_words = set(stopwords.words("english"))


def clean_text(text):
    # Handle empty or missing text
    if not isinstance(text, str):
        return ""

    # Convert to lowercase
    text = text.lower()

    # Remove punctuation
    translator = str.maketrans("", "", string.punctuation)
    text = text.translate(translator)

    # Tokenize text
    words = text.split()

    # Remove stopwords
    filtered_words = [
        word for word in words
        if word not in stop_words
    ]

    # Join words back together
    cleaned_text = " ".join(filtered_words)

    return cleaned_text
