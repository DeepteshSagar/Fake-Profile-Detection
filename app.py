import streamlit as st
import pandas as pd
import pickle as pkl

st.title("Fake Profile Detection")

# Load the trained model and scaler
with open('model.pkl', 'rb') as file:
    model = pkl.load(file)

with open('scaler.pkl', 'rb') as file:
    scaler = pkl.load(file)

with open('columns.pkl', 'rb') as file:
    columns = pkl.load(file)


# Input features
profile_pic = st.number_input("Profile pic status (1 for present, 0 for absent)")
len_username = st.number_input("Number of characters in username")
fullname_words = st.number_input("Number of words in fullname")
len_fullname = st.number_input("Number of characters in fullname")
username = st.number_input("Username == Fullname (1 for yes, 0 for no)")
description_length = st.number_input("Number of characters in description")
external_url = st.number_input("External URL present (1 for yes, 0 for no)")
private = st.number_input("Private account (1 for yes, 0 for no)")
num_posts = st.number_input("Number of posts")
num_followers = st.number_input("Number of followers")
num_follows = st.number_input("Number of follows")

# Combined input
features = [profile_pic, len_username, fullname_words, len_fullname, username,
            description_length, external_url, private, num_posts, num_followers, num_follows]

sample = pd.DataFrame([features], columns=columns)

# Predict only when button is clicked
if st.button("Predict"):
    scaled = scaler.transform(sample)
    prediction = model.predict(scaled)
    if prediction[0] == 1:
        st.success("The profile is likely fake.")
    else:
        st.success("The profile is likely real.")


