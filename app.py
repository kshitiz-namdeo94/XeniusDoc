import os
import sys
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv
import google.generativeai as genai

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="Gemini AI Content Generator",
    page_icon="✨",
    layout="centered"
)

# Retrieve API key with backwards-compatible fallback
GEMINI_API = os.getenv("GEMINI_API_KEY") or os.getenv("GEMINI_API")

st.title("✨ Gemini AI Content Generator")
st.caption("Direct text generation powered by Google Gemini.")

# Null-check on API key
if not GEMINI_API:
    st.error("Google Gemini API Key is missing! Please set `GEMINI_API_KEY` or `GEMINI_API` in your `.env` file.")
    st.info("Example `.env` entry: `GEMINI_API_KEY=AIzaSy...`")
    st.stop()

# Configure the API client safely
try:
    genai.configure(api_key=GEMINI_API)
except Exception as e:
    st.error(f"Failed to configure Gemini client: {str(e)}")
    st.stop()


# Cache the generative model instance across Streamlit reruns
@st.cache_resource
def get_gemini_model(model_name: str = "gemini-1.5-flash"):
    """Instantiate and cache the Gemini generative model."""
    return genai.GenerativeModel(model_name)


try:
    model = get_gemini_model("gemini-1.5-flash")
except Exception as e:
    st.error(f"Error loading Gemini model: {str(e)}")
    st.stop()

# Text input for user prompt
user_input = st.text_area("Enter a prompt:", placeholder="e.g. Write a brief summary of quantum computing...")

if st.button("Generate Content", type="primary", use_container_width=True):
    if not user_input.strip():
        st.warning("Please enter a prompt before generating content.")
    else:
        with st.spinner("Generating response with Gemini..."):
            try:
                response = model.generate_content(user_input)

                # Guard against safety-blocked or empty responses
                if response and hasattr(response, "text") and response.text:
                    st.subheader("Response:")
                    st.write(response.text)
                elif response and hasattr(response, "candidates") and response.candidates:
                    finish_reason = response.candidates[0].finish_reason
                    st.warning(f"Generation completed with reason: {finish_reason}. Text could not be extracted.")
                else:
                    st.warning("No content returned from the model. The response may have been blocked by safety filters.")
            except Exception as e:
                st.error(f"Error generating content from Gemini: {str(e)}")