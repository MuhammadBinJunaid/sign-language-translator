import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import time, threading, pyttsx3
from collections import deque

st.set_page_config(layout="wide", page_title="ASL Gesture Demo")
st.title("✋ ASL → Text & Voice (Rule-based Demo)")

# ------------------------
# Mediapipe setup
# ------------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False,
                       max_num_hands=2,
                       min_detection_confidence=0.5,
                       min_tracking_confidence=0.5)
mp_draw = mp.solutions.drawing_utils

# ------------------------
# Async speech
# ------------------------
def speak_async(text):
    def _speak():
        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()
        engine.stop()
    threading.Thread(target=_speak, daemon=True).start()

# ------------------------
# Rule-based gesture detection
# ------------------------
def detect_gesture(landmarks, results=None):
    coords = [(lm.x, lm.y) for lm in landmarks]

    # Hello 👋
    if coords[12][1] < 0.4 and coords[4][0] < coords[20][0]:
        return "hello"

    # Yes 👍 (fist closed)
    if coords[8][1] > coords[6][1] and coords[12][1] > coords[10][1] and coords[16][1] > coords[14][1]:
        return "yes"

    # No 👎 (fingers close)
    if coords[8][1] < coords[6][1] and coords[12][1] < coords[10][1] and coords[4][1] < coords[3][1]:
        return "no"

    # Thank you 🙏
    if coords[8][1] < coords[4][1] and coords[0][1] > 0.5:
        return "thank you"

    # Please 🤲
    if coords[4][0] > coords[20][0] and coords[8][1] < coords[6][1]:
        return "please"

    # Bathroom 🚻
    if coords[4][0] > coords[3][0] and coords[4][1] > coords[8][1]:
        return "bathroom"

    # More 🙌 (2 hands)
    if results and len(results.multi_hand_landmarks) == 2:
        return "more"

    # Love ❤️ (2 hands near chest)
    if results and len(results.multi_hand_landmarks) == 2:
        return "love"

    # Sad 😢
    if coords[8][1] > 0.7 and coords[0][1] > 0.6:
        return "sad"

    # Done ✅
    if coords[8][1] < coords[6][1] and coords[12][1] < coords[10][1] and coords[16][1] < coords[14][1]:
        return "done"

    # Sorry 🙇 (closed fist)
    if coords[8][1] > coords[6][1] and coords[12][1] > coords[10][1]:
        return "sorry"

    # Water 💧 (3 fingers up)
    if coords[8][1] < coords[6][1] and coords[12][1] < coords[10][1] and coords[16][1] < coords[14][1]:
        return "water"

    return "..."

# ------------------------
# Buttons
# ------------------------
colA, colB = st.columns([1, 1])
with colA:
    if st.button("▶️ Start Webcam"):
        st.session_state.run = True
with colB:
    if st.button("⏹️ Stop"):
        st.session_state.run = False

# ------------------------
# Placeholders
# ------------------------
video_placeholder = st.empty()
pred_box = st.empty()
transcript_box = st.empty()

if "transcript" not in st.session_state:
    st.session_state.transcript = []

if "run" not in st.session_state:
    st.session_state.run = False

# ------------------------
# Main loop
# ------------------------
if st.session_state.run:
    cap = cv2.VideoCapture(0)
    last_time = 0
    last_pred = ""
    buffer = deque(maxlen=5)

    while st.session_state.run:
        ret, frame = cap.read()
        if not ret:
            st.warning("⚠️ Webcam not found.")
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        label = "..."
        if results.multi_hand_landmarks:
            for handLms in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)
                label = detect_gesture(handLms.landmark, results)
                buffer.append(label)

        # Smoothing
        if buffer:
            most_common = max(set(buffer), key=buffer.count)
            label = most_common

        if label != "..." and label != last_pred:
            last_pred = label
            st.session_state.transcript.append(label)
            speak_async(label)

        cv2.putText(frame, f"Pred: {label}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        video_placeholder.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB")
        pred_box.markdown(f"### 📝 Prediction: **{label}**")
        transcript_box.markdown("**Transcript:** " + " ".join(st.session_state.transcript))

    cap.release()
else:
    st.info("➡️ Press **Start Webcam** to begin.")
