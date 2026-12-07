
import streamlit as st
import numpy as np
import pickle
import re
from pathlib import Path
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="EmotiSense | Emotion Detection",
    page_icon="🧠",
    layout="wide"
)

# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "Artifacts" / "BiGRU_Model.keras"
TOKENIZER_PATH = BASE_DIR / "Artifacts" / "tokenizer.pkl"

MAX_LEN = 50

EMOTIONS = [
    "Sadness",
    "Joy",
    "Love",
    "Anger",
    "Fear",
    "Surprise"
]

EMOJI = {
    "Sadness": "😢",
    "Joy": "😊",
    "Love": "❤️",
    "Anger": "😡",
    "Fear": "😨",
    "Surprise": "😲"
}

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #101426, #1c1735);
    color: white;
}

.main-title {
    text-align: center;
    font-size: 42px;
    font-weight: 700;
    color: #ffffff;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    color: #b9b8d3;
    font-size: 16px;
    margin-bottom: 35px;
}

.result-card {
    background: linear-gradient(135deg, #30265b, #47316b);
    padding: 28px;
    border-radius: 18px;
    text-align: center;
    border: 1px solid #66518d;
    margin-top: 20px;
}

.result-emoji {
    font-size: 65px;
}

.result-emotion {
    font-size: 30px;
    font-weight: bold;
    color: #ffffff;
}

.result-confidence {
    color: #c8b9ff;
    font-size: 18px;
}

.stTextArea textarea {
    background-color: #201e37 !important;
    color: white !important;
    border: 1px solid #66518d !important;
    border-radius: 12px !important;
}

.stButton button {
    background: linear-gradient(90deg, #8b5cf6, #ec4899);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 25px;
    font-weight: bold;
    width: 100%;
}

.stButton button:hover {
    border: 1px solid white;
    color: white;
}

section[data-testid="stSidebar"] {
    background-color: #17152b;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# LOAD MODEL AND TOKENIZER
# --------------------------------------------------

@st.cache_resource
def load_artifacts():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    if not TOKENIZER_PATH.exists():
        raise FileNotFoundError(
            f"Tokenizer file not found: {TOKENIZER_PATH}"
        )

    model = load_model(MODEL_PATH)

    with open(TOKENIZER_PATH, "rb") as file:
        tokenizer = pickle.load(file)

    return model, tokenizer


# --------------------------------------------------
# TEXT PREPROCESSING
# --------------------------------------------------

def clean_text(text):

    text = text.lower()
    text = re.sub(r"'", "", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

def predict_emotion(text, model, tokenizer):

    cleaned_text = clean_text(text)

    sequence = tokenizer.texts_to_sequences([cleaned_text])

    padded_sequence = pad_sequences(
        sequence,
        maxlen=MAX_LEN,
        padding="post",
        truncating="post"
    )

    predictions = model.predict(
        padded_sequence,
        verbose=0
    )

    probabilities = predictions[0]

    predicted_index = int(np.argmax(probabilities))

    emotion = EMOTIONS[predicted_index]
    confidence = float(probabilities[predicted_index])

    return emotion, confidence, probabilities


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">🧠 EmotiSense</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI-Powered Emotion Detection Using Deep Learning</div>',
    unsafe_allow_html=True
)

st.divider()

# --------------------------------------------------
# LOAD RESOURCES
# --------------------------------------------------

try:
    model, tokenizer = load_artifacts()
    st.success("AI Model loaded successfully!")

except Exception as error:
    st.error(f"Unable to load model: {error}")
    st.stop()


# --------------------------------------------------
# MAIN INTERFACE
# --------------------------------------------------

left, right = st.columns([1.2, 0.8], gap="large")

with left:

    st.subheader("💬 Enter Your Text")

    user_text = st.text_area(
        "Write something to analyze its emotion:",
        placeholder="Example: I am really happy today because I achieved my goals!",
        height=180,
        max_chars=2000,
        label_visibility="collapsed"
    )

    analyze = st.button(
        "✨ Analyze Emotion",
        use_container_width=True
    )

    st.caption(
        "EmotiSense identifies emotions from text using a trained BiGRU model."
    )


with right:

    st.subheader("🎯 Supported Emotions")

    for emotion in EMOTIONS:
        st.write(f"{EMOJI[emotion]}  **{emotion}**")


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

if analyze:

    if not user_text.strip():
        st.warning("Please enter some text first.")

    else:

        with st.spinner("Analyzing your emotions..."):

            try:
                emotion, confidence, probabilities = predict_emotion(
                    user_text,
                    model,
                    tokenizer
                )

                st.divider()

                st.subheader("📊 Emotion Analysis Results")

                st.markdown(
                    f"""
                    <div class="result-card">
                        <div class="result-emoji">
                            {EMOJI[emotion]}
                        </div>
                        <div class="result-emotion">
                            {emotion}
                        </div>
                        <div class="result-confidence">
                            Confidence: {confidence * 100:.2f}%
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.write("")

                st.subheader("Emotion Probability Distribution")

                probability_data = {
                    emotion_name: float(probability)
                    for emotion_name, probability
                    in zip(EMOTIONS, probabilities)
                }

                st.bar_chart(probability_data)

                st.subheader("Detailed Probabilities")

                for emotion_name, probability in probability_data.items():

                    col1, col2 = st.columns([3, 1])

                    with col1:
                        st.write(
                            f"{EMOJI[emotion_name]} **{emotion_name}**"
                        )

                        st.progress(
                            min(1.0, max(0.0, probability))
                        )

                    with col2:
                        st.write(
                            f"**{probability * 100:.2f}%**"
                        )

            except Exception as error:
                st.error(f"Prediction failed: {error}")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    """
    <div style="text-align:center;color:#aaa;">
        EmotiSense | Built with Python, TensorFlow, BiGRU and Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
