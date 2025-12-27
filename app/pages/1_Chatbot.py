import streamlit as st
from google import genai
import os
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())

st.set_page_config(page_title="Chatbot", page_icon="💬")

st.title("💬 Gemini Chatbot")
st.write("Chat with Gemini using your prediction and habits as context.")

# --- Get prediction + feature context from main page ---
pred = st.session_state.get("last_pred", None)

# Optional (recommended): also pass the actual numbers from main page
screen_time = st.session_state.get("last_screen_time", None)      # mins/day
social_media = st.session_state.get("last_social_media", None)    # mins/day
sleep_hours = st.session_state.get("last_sleep_hours", None)      # hours/night

if pred is None:
    st.warning("No prediction found yet. Go back to the main page and click Predict first.")
    st.stop()

st.info(f"🧠 Your latest prediction: **{pred}**")

# Show habits if available
if screen_time is not None and social_media is not None and sleep_hours is not None:
    st.caption(
        f"Context used by the model → Screen time: **{screen_time}** mins/day, "
        f"Social media: **{social_media}** mins/day, Sleep: **{sleep_hours}** hours/night"
    )
else:
    st.caption("Tip: pass screen_time / social_media / sleep_hours via session_state from the main page for better advice.")

# --- Gemini client ---
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    st.error("Missing GEMINI_API_KEY environment variable.")
    st.stop()

client = genai.Client(api_key=api_key)

# --- Create chat once per session (keeps memory) ---
if "gemini_chat" not in st.session_state:
    st.session_state.gemini_chat = client.chats.create(model="gemini-2.5-flash")

# --- Chat history for Streamlit UI ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# ✅ One-time context injection per prediction (and redo if prediction changes)
last_context_pred = st.session_state.get("context_pred_value", None)
needs_context_refresh = (st.session_state.get("did_send_context", False) is False) or (last_context_pred != pred)

if needs_context_refresh:
    st.session_state.did_send_context = True
    st.session_state.context_pred_value = pred

    # Build a strong, clear context message ONCE.
    # This becomes part of the chat history inside Gemini, so future user messages make sense.
    habits_text = ""
    if screen_time is not None and social_media is not None and sleep_hours is not None:
        habits_text = (
            f"- Screen time: {screen_time} mins/day\n"
            f"- Social media time: {social_media} mins/day\n"
            f"- Sleep: {sleep_hours} hours/night\n"
        )
    else:
        habits_text = (
            "- Screen time: (not provided)\n"
            "- Social media time: (not provided)\n"
            "- Sleep: (not provided)\n"
        )

    context_message = f"""
You are a supportive mental-wellbeing coach (not a medical professional).
You are helping the user interpret an ML model prediction about their mental state.

IMPORTANT CONTEXT:
- The prediction is based on daily habits: screen time, social media time, and sleep hours.
- The user’s latest ML prediction label is: {pred}
- The user’s habits are:
{habits_text}

BEHAVIOR RULES:
- Use BOTH the prediction and the habit inputs when giving advice.
- Give practical, safe, non-judgmental suggestions (small steps).
- Ask 1–2 gentle follow-up questions to personalize advice.
- Do not diagnose or claim certainty (this is a model output).
- If the user mentions self-harm, suicide, or immediate danger:
  encourage them to seek immediate help and contact local emergency services or a trusted person.

Now, send your FIRST message:
1) Briefly introduce yourself in 1–2 lines.
2) Give tailored advice based on the prediction + habits.
3) Ask 1–2 follow-up questions.
"""

    # Send to Gemini (internal), then show it in the UI
    resp = st.session_state.gemini_chat.send_message(context_message)
    st.session_state.messages.append({"role": "assistant", "content": resp.text})

# --- Display chat messages ---
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

# --- User input (send ONLY the user's text; Gemini already has context) ---
prompt = st.chat_input("Type your message...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        resp = st.session_state.gemini_chat.send_message(prompt)
        st.markdown(resp.text)

    st.session_state.messages.append({"role": "assistant", "content": resp.text})

# --- Clear chat ---
st.divider()
if st.button("🧹 Clear chat"):
    st.session_state.messages = []
    st.session_state.gemini_chat = client.chats.create(model="gemini-2.5-flash")
    st.session_state.did_send_context = False
    st.session_state.context_pred_value = None
    st.rerun()
