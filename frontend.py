import streamlit as st
import requests
import json

# Set page config
st.set_page_config(page_title="Sentiment Analysis", page_icon="🤖", layout="centered")

st.title("Sentiment Analysis Deployment 🚀")
st.subheader("Optimized Gaussian Naive Bayes + GloVe + PCA")

st.markdown("""
This application interacts directly with an underlying **Flask API**.
- The frontend (this app) receives the text.
- The text is passed to the Flask backend via `POST /predict`.
- The Flask API processes the text dynamically (Scheme 3 mapping) to GloVe then PCA + GNB.
- Returns the required JSON structure `{"sentiment": "positive", "confidence": 0.94}`.
""")

# Flask API Endpoint
API_URL = "http://127.0.0.1:5000/predict"

# Default text from your problem description
user_input = st.text_area("Enter your review or text here:", "I love this product")

if st.button("Predict Sentiment"):
    if not user_input.strip():
        st.warning("Please enter some text to predict.")
    else:
        with st.spinner("Calling API..."):
            try:
                # 1. Prepare POST packet strictly to match requirements
                payload = {"text": user_input}
                
                # 2. Call the Flask API
                response = requests.post(API_URL, json=payload)
                
                # 3. Present the response
                if response.status_code == 200:
                    data = response.json()
                    
                    sentiment = data.get("sentiment", "unknown").upper()
                    confidence = data.get("confidence", 0.0)
                    
                    st.success(f"**Predicted Sentiment:** {sentiment}")
                    
                    # Output the JSON as requested by the task explicitly
                    st.markdown("### Raw API JSON Output:")
                    st.json(data)
                else:
                    st.error(f"API returned an error ({response.status_code}): {response.text}")
                    
            except requests.exceptions.ConnectionError:
                st.error("**Connection Error:** Cannot reach the Flask API. Make sure you run `python api.py` in a completely separate terminal first!")
