import streamlit as st
from google import genai
import os
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())

st.set_page_config(page_title="Chatbot", page_icon="💬")

st.title("💬 Gemini Chatbot")
st.write("Chat with Gemini using your prediction as context.")

# --- Get prediction context from main page ---
pred = st.session_state.get("last_pred", None)

if pred is None:
    st.warning("No prediction found yet. Go back to the main page and click Predict first.")
    st.stop()

st.info(f"🧠 Your latest prediction: **{pred}**")

# --- Gemini client (use env var GEMINI_API_KEY) ---
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    st.error("Missing GEMINI_API_KEY environment variable.")
    st.stop()

client = genai.Client(api_key=api_key)

# --- Create chat once per session (so it keeps memory) ---
if "gemini_chat" not in st.session_state:
    st.session_state.gemini_chat = client.chats.create(model="gemini-2.5-flash")

# --- Chat history ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# ✅ Run ONLY ONCE: auto-intro + advice after user arrives with a prediction
# (also re-run if prediction changes)
last_intro_pred = st.session_state.get("intro_pred_value", None)
if st.session_state.get("did_intro", False) is False or last_intro_pred != pred:
    st.session_state.did_intro = True
    st.session_state.intro_pred_value = pred

    intro_prompt = f"""
You are a supportive mental-wellbeing assistant (not a medical professional).
The user's ML prediction is: {pred}.

Do 3 things:
1) Introduce yourself briefly in 1-2 lines.
2) Give practical, safe, non-judgmental advice tailored to the prediction.
3) Ask 1-2 gentle follow-up questions.

Safety:
- Do not diagnose.
- If the user mentions self-harm, suicide, or danger, encourage immediate help and local emergency resources.
"""

    resp = st.session_state.gemini_chat.send_message(intro_prompt)
    st.session_state.messages.append({"role": "assistant", "content": resp.text})

# --- Display chat messages ---
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

# --- User input ---
prompt = st.chat_input("Type your message...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    contextual_prompt = f"""
You are a supportive mental-wellbeing assistant (not a medical professional).
The user's ML prediction is: {pred}.
Give practical, safe, non-judgmental advice and ask 1-2 gentle follow-up questions.
If user mentions self-harm or danger, encourage seeking immediate professional help.

User message: {prompt}
"""
    with st.chat_message("assistant"):
        resp = st.session_state.gemini_chat.send_message(contextual_prompt)
        st.markdown(resp.text)

    st.session_state.messages.append({"role": "assistant", "content": resp.text})

# Optional: clear chat button
st.divider()
if st.button("🧹 Clear chat"):
    st.session_state.messages = []
    st.session_state.gemini_chat = client.chats.create(model="gemini-2.5-flash")
    st.session_state.did_intro = False
    st.session_state.intro_pred_value = None
    st.rerun()
