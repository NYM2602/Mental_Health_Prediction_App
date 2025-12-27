import streamlit as st
import joblib
import numpy as np
from google import genai
import os
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

st.set_page_config(page_title="Mental State Predictor", page_icon="🧠")

@st.cache_resource
def load_model():
    return joblib.load("..\\models\\best_model.pkl")

model = load_model()

@st.cache_resource
def load_scaler():
    return joblib.load("..\\scalers\\scaler.pkl")
scaler = load_scaler()

st.title("🧠 Mental State Predictor")
st.write("Enter your daily habits to get a prediction.")

# --- Session state init (streamlit-only) ---
if "show_chat" not in st.session_state:
    st.session_state.show_chat = False
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_pred" not in st.session_state:
    st.session_state.last_pred = None
if "last_conf" not in st.session_state:
    st.session_state.last_conf = None
if "last_inputs" not in st.session_state:
    st.session_state.last_inputs = None

screen_time = st.number_input(
    "Minimum Daily Screen Time (mins/day)",
    min_value=0.0, max_value=1440.0, value=180.0, step=1.0
)
social_media = st.number_input(
    "Minimum Daily Social Media Time (mins/day)",
    min_value=0.0, max_value=1440.0, value=120.0, step=1.0
)
sleep_hours = st.number_input(
    "Sleep (hours/night)",
    min_value=0.0, max_value=24.0, value=7.0, step=0.1
)

# -------------------- PREDICT (UNCHANGED MODEL LOGIC) --------------------
if st.button("Predict"):
    X = np.array([[screen_time, social_media, sleep_hours]])
    X = scaler.transform(X)
    pred_id = int(model.predict(X)[0])

    label_map = {0: "Healthy", 1: "At Risk", 2: "Stressed"}
    pred = label_map[pred_id]

    st.success(f"Prediction: **{pred}**")

    st.session_state["last_pred"] = pred
    st.session_state["last_inputs"] = {
        "screen_time": screen_time,
        "social_media": social_media,
        "sleep_hours": sleep_hours,
    }

    st.session_state["go_to_chat"] = True
    st.session_state["last_screen_time"] = screen_time
    st.session_state["last_social_media"] = social_media
    st.session_state["last_sleep_hours"] = sleep_hours

    
if st.session_state.get("go_to_chat", False):
    if st.button("💬 Get Advice from Chatbot"):
        st.switch_page("pages/1_Chatbot.py")

