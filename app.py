import streamlit as st
import pickle

# Load
model = pickle.load(open("model.pkl", "rb"))
tfidf = pickle.load(open("tfidf.pkl", "rb"))

st.title("Sentiment Analysis App")

review = st.text_area("Enter your review:")

if st.button("Predict"):
    vector = tfidf.transform([review])
    prediction = model.predict(vector)[0]

    if prediction == 1:
        st.success("Positive Review 😊")
    else:
        st.error("Negative Review 😞")
