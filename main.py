
import os

# Configure TensorFlow logging BEFORE importing TensorFlow/Keras
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from pathlib import Path
from contextlib import asynccontextmanager

import numpy as np
import pickle
import re

from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from pydantic import BaseModel, Field


# ============================================================
# 1. PROJECT PATHS AND CONSTANTS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

# Model Path
model_path = BASE_DIR / "Artifacts" / "BiGRU_Model.keras"

# Tokenizer Path
tokenizer_path = BASE_DIR / "Artifacts" / "tokenizer.pkl"

# Static Directory
static_path = BASE_DIR / "static"

# Maximum Sequence Length
max_sequence_length = 50

# Emotion Labels
emotion_labels = [
    "sadness",
    "joy",
    "love",
    "anger",
    "fear",
    "surprise"
]

# Emotion Emojis
EMOTION_EMOJIS = {
    "sadness": "😢",
    "joy": "😄",
    "love": "❤️",
    "anger": "😠",
    "fear": "😨",
    "surprise": "😲"
}


# ============================================================
# 2. TEXT PREPROCESSING
# ============================================================

def preprocess_text(text: str) -> str:

    text = text.lower()

    # Remove apostrophes
    text = re.sub(r"'", "", text)

    # Remove special characters and punctuation
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ============================================================
# 3. REQUEST AND RESPONSE SCHEMAS
# ============================================================

class TextInput(BaseModel):

    text: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The sentence to analyze",
        json_schema_extra={
            "example": "I feel so happy and excited"
        }
    )


class PredictionResponse(BaseModel):

    text: str
    predicted_emotion: str
    confidence: float
    all_probabilities: dict[str, float]


class HealthResponse(BaseModel):

    status: str
    model_loaded: bool


# ============================================================
# 4. MODEL LOADING AND LIFESPAN MANAGEMENT
# ============================================================

dl_model = {}


@asynccontextmanager
async def lifespan(app: FastAPI):

    print("\nStarting EmotiSense application...")

    try:

        # Check required files
        if not model_path.is_file():
            raise FileNotFoundError(
                f"BiGRU model not found: {model_path}"
            )

        if not tokenizer_path.is_file():
            raise FileNotFoundError(
                f"Tokenizer not found: {tokenizer_path}"
            )

        if not static_path.is_dir():
            raise FileNotFoundError(
                f"Static directory not found: {static_path}"
            )

        # Load BiGRU Model
        print("\nLoading BiGRU model...")

        dl_model["BiGRU"] = load_model(
            str(model_path)
        )

        print("BiGRU model loaded successfully!")

        # Load Tokenizer
        print("\nLoading tokenizer...")

        with open(tokenizer_path, "rb") as file:
            dl_model["Tokenizer"] = pickle.load(file)

        print("Tokenizer loaded successfully!")

        print("\nEmotiSense application started successfully!")

        yield

    except Exception as e:

        print(f"\nSTARTUP ERROR: {repr(e)}")

        raise

    finally:

        dl_model.clear()

        print("\nModel and tokenizer cleared.")
        print("Application shutdown complete.")


# ============================================================
# 5. FASTAPI APPLICATION CONFIGURATION
# ============================================================

app = FastAPI(
    title="EmotiSense - AI Emotion Detection",
    description="Emotion classification using a BiGRU deep learning model.",
    version="1.0.0",
    lifespan=lifespan
)


# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Mount Static Files
app.mount(
    "/static",
    StaticFiles(directory=str(static_path)),
    name="static"
)


# ============================================================
# 6. API ENDPOINTS
# ============================================================

# A. Homepage
@app.get("/", include_in_schema=False)
def server_ui():

    return FileResponse(
        static_path / "index.html"
    )


# B. Health Check
@app.get("/health", response_model=HealthResponse)
def health_check():

    is_loaded = (
        dl_model.get("BiGRU") is not None
        and dl_model.get("Tokenizer") is not None
    )

    return HealthResponse(
        status="Server is running",
        model_loaded=is_loaded
    )


# C. Emotion Prediction
@app.post(
    "/predict",
    response_model=PredictionResponse
)
def predict_emotion(text_input: TextInput):

    # Retrieve loaded model and tokenizer
    BiGRU_model = dl_model.get("BiGRU")

    tokenizer_model = dl_model.get("Tokenizer")

    # Check model availability
    if BiGRU_model is None or tokenizer_model is None:

        raise HTTPException(
            status_code=503,
            detail="Model is not loaded yet. Please try again later."
        )

    try:

        # 1. Preprocess input text
        cleaned_text = preprocess_text(
            text_input.text
        )

        if not cleaned_text:
            raise HTTPException(
                status_code=422,
                detail="Please enter meaningful text."
            )

        # 2. Tokenize text
        tokenized_text = tokenizer_model.texts_to_sequences(
            [cleaned_text]
        )

        # 3. Pad sequences
        padded_sequence = pad_sequences(
            tokenized_text,
            maxlen=max_sequence_length,
            padding="post",
            truncating="post"
        )

        # 4. Predict emotion
        probabilities = BiGRU_model.predict(
            padded_sequence,
            verbose=0
        )[0]

        # Validate model output
        if len(probabilities) != len(emotion_labels):
            raise ValueError(
                "Model output does not match the number of emotion labels."
            )

        # 5. Get highest probability emotion
        top_emotion_index = int(
            np.argmax(probabilities)
        )

        predicted_emotion = emotion_labels[
            top_emotion_index
        ]

        confidence = float(
            probabilities[top_emotion_index]
        )

        # 6. Get all emotion probabilities
        all_probabilities = {
            label: float(prob)
            for label, prob in zip(
                emotion_labels,
                probabilities
            )
        }

        # 7. Return response
        return PredictionResponse(
            text=text_input.text,
            predicted_emotion=predicted_emotion,
            confidence=confidence,
            all_probabilities=all_probabilities
        )

    except HTTPException:
        raise

    except Exception as e:

        print(f"PREDICTION ERROR: {repr(e)}")

        raise HTTPException(
            status_code=500,
            detail="An error occurred during emotion prediction."
        )
