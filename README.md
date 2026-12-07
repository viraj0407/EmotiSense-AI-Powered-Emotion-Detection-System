# 🧠 EmotiSense – AI-Powered Emotion Detection System

EmotiSense is an AI-powered text emotion detection application that uses a **Bidirectional Gated Recurrent Unit (BiGRU)** deep learning model to identify emotions from user-provided text.

Live demo: https://emotisense-ai-powered-emotion-detection-system-bhahrbhnfqwg2kw.streamlit.app/

The application analyzes text and predicts one of six emotions: **Joy, Sadness, Love, Anger, Fear, and Surprise**. It provides an interactive interface to display the predicted emotion, confidence score, and emotion probability distribution.

## 🚀 Features

- **AI-Based Emotion Detection:** Uses a trained BiGRU deep learning model.
- **Six Emotion Categories:** Detects Joy, Sadness, Love, Anger, Fear, and Surprise.
- **Text Preprocessing:** Performs text cleaning, tokenization, and sequence padding.
- **Real-Time Prediction:** Generates emotion predictions from user input.
- **Confidence Score:** Displays the model's confidence for the predicted emotion.
- **Probability Distribution:** Visualizes prediction probabilities across all six emotions.
- **Interactive UI:** Provides a user-friendly interface using Streamlit.
- **FastAPI Support:** Includes a FastAPI backend for API-based inference.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras |
| Deep Learning Architecture | Bidirectional GRU (BiGRU) |
| Data Processing | NumPy |
| NLP | Text Preprocessing, Tokenization, Sequence Padding |
| Backend API | FastAPI |
| Frontend | HTML, CSS, JavaScript |
| Deployment Interface | Streamlit |
| Model Storage | Keras, Pickle |

## 📂 Project Structure

```text
Sentiment-Analysis/
│
├── main.py
├── app.py
├── requirements.txt
├── README.md
│
├── Artifacts/
│   ├── BiGRU_Model.keras
│   └── tokenizer.pkl
│
├── static/
│   ├── index.html
│   ├── style.css
│   └── script.js
│
└── venv/
```

## 🧠 Model Architecture

EmotiSense uses a **Bidirectional GRU (BiGRU)** neural network for text-based emotion classification.

A BiGRU processes text sequences in both forward and backward directions, allowing the model to learn contextual information from both sides of a word.

### Prediction Pipeline

1. **Text Input:** The user enters a sentence or paragraph.
2. **Text Cleaning:** Converts text to lowercase and removes unnecessary characters.
3. **Tokenization:** Converts words into numerical sequences using the trained tokenizer.
4. **Sequence Padding:** Adjusts the sequence to a fixed length of 50.
5. **Model Inference:** Passes the processed sequence to the trained BiGRU model.
6. **Emotion Classification:** Selects the emotion with the highest predicted probability.
7. **Result Visualization:** Displays the predicted emotion, confidence score, and probability distribution.

## 😊 Supported Emotions

| Emotion | Emoji |
|---|---|
| Joy | 😊 |
| Sadness | 😢 |
| Love | ❤️ |
| Anger | 😡 |
| Fear | 😨 |
| Surprise | 😲 |

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
```

### 2. Navigate to the Project Directory

```bash
cd Sentiment-Analysis
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

**Windows:**

```powershell
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit Application

```bash
streamlit run app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

## 🌐 Running the FastAPI Backend

The project also includes a FastAPI backend for API-based emotion prediction.

Start the backend using:

```bash
uvicorn main:app --reload
```

Open the API documentation:

```text
http://127.0.0.1:8000/docs
```

Check application health:

```text
http://127.0.0.1:8000/health
```

## ☁️ Deployment

The Streamlit application can be deployed using **Streamlit Community Cloud**.

1. Push the project files to a GitHub repository.
2. Visit [Streamlit Community Cloud](https://share.streamlit.io/).
3. Connect your GitHub account.
4. Select the EmotiSense repository.
5. Set the main file path to `app.py`.
6. Click **Deploy**.

Make sure the trained model and tokenizer are accessible to the deployed application. For large model files, consider Git LFS or external model storage.

## 📌 Future Improvements

- Improve emotion classification performance with larger and more diverse datasets.
- Add multilingual emotion detection.
- Support emotion detection from audio and speech.
- Implement user authentication and prediction history.
- Add model evaluation metrics and visual analytics.
- Deploy the FastAPI backend separately for scalable API integration.

## 🎯 Project Objective

The primary objective of EmotiSense is to demonstrate how deep learning and Natural Language Processing can be used to understand emotional context in human language.

This project combines deep learning model development, API integration, text processing, and web application development into an end-to-end AI solution.


**Viraj Chavan**

MSc Mathematics & Data Science | AI/ML Enthusiast

- **GitHub:** [Viraj0407](https://github.com/Viraj0407)
- **LinkedIn:** [Viraj Chavan](https://www.linkedin.com/in/viraj-chavan-ba8401327/)

---

⭐ If you find this project interesting, consider giving the repository a star!

**EmotiSense – Turning Text into Emotional Insights with AI.**
