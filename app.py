import streamlit as st
import pandas as pd
import pickle as pkl
import os

# ── Page Setup ─────────────────────────────────────────────────────────────────────
# This is the first thing Streamlit reads — it sets the browser tab title and icon.
st.set_page_config(
    page_title="Deeptesh's Fake Profile Detector",
    page_icon="🔍",
    layout="centered"
)

# ── Header ─────────────────────────────────────────────────────────────────────────
st.title("🔍Fake Profile Detector")
st.markdown(
    "Fill in the profile details below and hit **Predict**. "
    "The model will tell you whether the account looks real or fake — "
    "and how confident it is about that call."
)
st.divider()

# ── Load the Trained Model and Preprocessing Files ────────────────────────────────
# We saved three files after training in the notebook:
#   model.pkl   → the trained Logistic Regression model
#   scaler.pkl  → the StandardScaler fitted on training data
#   columns.pkl → the exact column order the model expects
#
# @st.cache_resource makes sure these are loaded only once.
# Without this, Streamlit would reload them on every single user interaction — wasteful.

@st.cache_resource
def load_artifacts():
    required_files = ['model.pkl', 'scaler.pkl', 'columns.pkl']
    missing = [f for f in required_files if not os.path.exists(f)]

    if missing:
        raise FileNotFoundError(
            f"These required files are missing: {', '.join(missing)}. "
            "Please run the notebook first to train the model and generate them."
        )
    with open('model.pkl', 'rb') as f:
        model = pkl.load(f)

    with open('scaler.pkl', 'rb') as f:
        scaler = pkl.load(f)

    with open('columns.pkl', 'rb') as f:
        columns = pkl.load(f)

    return model, scaler, columns

# If the pkl files are missing for some reason, we stop the app immediately
# and show a helpful message rather than letting it crash with a confusing error.
try:
    model, scaler, columns = load_artifacts()
    st.success("Model loaded and ready.")
except FileNotFoundError as e:
    st.error(f"⚠️ {e}")
    st.stop()

# ── Input Section ──────────────────────────────────────────────────────────────────
# We split the inputs into two columns so the page doesn't feel like a long boring form.
# Left column handles binary/ratio features; right column handles count-based ones.

st.subheader("📋 Enter Profile Details")

col1, col2 = st.columns(2)

with col1:
    st.markdown("**Account Identity**")

    profile_pic = st.selectbox(
        "Has a profile picture?",
        options=[1, 0],
        format_func=lambda x: "Yes" if x else "No",
        help="Fake accounts often skip setting a profile photo."
    )

    len_username = st.slider(
        "Numeric ratio in username",
        min_value=0.0, max_value=1.0, value=0.0, step=0.01,
        help="What fraction of the username is numbers? e.g. 'user123' → 0.5"
    )

    fullname_words = st.number_input(
        "Words in full name",
        min_value=0, max_value=20, value=2, step=1,
        help="How many words make up the full name? e.g. 'John Doe' → 2"
    )

    len_fullname = st.slider(
        "Numeric ratio in full name",
        min_value=0.0, max_value=1.0, value=0.0, step=0.01,
        help="What fraction of the full name is numbers?"
    )

    name_eq_username = st.selectbox(
        "Full name same as username?",
        options=[0, 1],
        format_func=lambda x: "Yes" if x else "No",
        help="Real users usually have different display names and usernames."
    )

with col2:
    st.markdown("**Account Activity**")

    description_len = st.number_input(
        "Bio / description length (characters)",
        min_value=0, max_value=500, value=50, step=1,
        help="Number of characters in the profile bio."
    )

    external_url = st.selectbox(
        "Has an external URL in bio?",
        options=[0, 1],
        format_func=lambda x: "Yes" if x else "No"
    )

    private = st.selectbox(
        "Private account?",
        options=[0, 1],
        format_func=lambda x: "Yes" if x else "No"
    )

    num_posts = st.number_input(
        "Number of posts",
        min_value=0, max_value=100000, value=10, step=1
    )

    num_followers = st.number_input(
        "Number of followers",
        min_value=0, max_value=10000000, value=100, step=1
    )

    num_follows = st.number_input(
        "Number of accounts followed",
        min_value=0, max_value=10000, value=100, step=1
    )

# ── Prediction ─────────────────────────────────────────────────────────────────────
st.divider()

if st.button("🔍 Predict", use_container_width=True, type="primary"):

    # Assemble the input into a DataFrame using the exact column names and order
    # that the model was trained on. Column order matters — a mismatch would
    # silently produce wrong predictions.
    features = [
        profile_pic, len_username, fullname_words, len_fullname,
        name_eq_username, description_len, external_url, private,
        num_posts, num_followers, num_follows
    ]
    sample = pd.DataFrame([features], columns=columns)

    try:
        # Scale the input the same way we scaled training data in the notebook.
        # We call .transform() here (not fit_transform) because the scaler
        # is already fitted — we just want to apply the same transformation.
        scaled = scaler.transform(sample)

        prediction  = model.predict(scaled)
        probability = model.predict_proba(scaled)

        real_conf = probability[0][0] * 100
        fake_conf = probability[0][1] * 100

        st.subheader("🧾 Result")

        if prediction[0] == 1:
            st.error("🚨 This profile looks **FAKE**")
        else:
            st.success("✅ This profile looks **REAL**")

        # Show confidence scores side by side so it's easy to compare.
        col_a, col_b = st.columns(2)
        col_a.metric("Real Confidence", f"{real_conf:.1f}%")
        col_b.metric("Fake Confidence", f"{fake_conf:.1f}%")

        # A visual bar showing how strongly the model leans toward fake.
        st.progress(
            int(fake_conf),
            text=f"Fake probability: {fake_conf:.1f}%"
        )

        # Explain what the confidence means in plain language.
        if fake_conf >= 80:
            st.warning("The model is quite sure this is a fake account.")
        elif fake_conf >= 50:
            st.info("The model leans fake, but isn't very confident. Treat this as a flag, not a verdict.")
        else:
            st.info("The model leans real. The lower the fake probability, the more genuine the profile looks.")

    except Exception as e:
        st.error(f"Something went wrong during prediction: {e}")
