"""
Day 7 Project: Movie Review Sentiment Classifier
Features: TF-IDF, Logistic Regression, Stopwords, Feature Extraction
"""

import nltk
from nltk.corpus import movie_reviews
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import numpy as np

def main():
    # 1. Download and load the dataset
    print("Downloading movie reviews dataset...")
    nltk.download('movie_reviews', quiet=True)
    
    # Load documents and labels
    documents = []
    labels = []
    for category in movie_reviews.categories():
        for fileid in movie_reviews.fileids(category):
            # Join list of words into a single string per document
            documents.append(" ".join(movie_reviews.words(fileid)))
            labels.append(category) # 'pos' or 'neg'

    print(f"Loaded {len(documents)} reviews.")

    # 2. Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        documents, labels, test_size=0.2, random_state=42
    )

    # 3. TF-IDF Vectorization
    print("Vectorizing text using TF-IDF...")
    vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # 4. Train Logistic Regression Model
    print("Training Logistic Regression Model...")
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_vec, y_train)

    # 5. Evaluate the Model
    predictions = model.predict(X_test_vec)
    print("\n=== Classification Report ===")
    print(classification_report(y_test, predictions))

    # 6. Extract Most Predictive Words
    print("\n=== Most Predictive Words ===")
    feature_names = np.array(vectorizer.get_feature_names_out())
    coefs = model.coef_[0]
    
    # Sort coefficients (lowest = negative impact, highest = positive impact)
    sorted_indices = np.argsort(coefs)
    top_negative = feature_names[sorted_indices[:10]]
    top_positive = feature_names[sorted_indices[-10:]]

    print(f"Top 10 Negative Words: {', '.join(top_negative)}")
    print(f"Top 10 Positive Words: {', '.join(top_positive)}")

if __name__ == "__main__":
    main()