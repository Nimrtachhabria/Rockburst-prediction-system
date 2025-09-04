⛏ Rockburst Prediction System

📌 Overview


This project predicts rockburst intensity levels (0–3) using a deep learning model (CNN-BiGRU with Attention).
It also includes a human-in-the-loop system where engineers can:

1.Enter sensor values and get predictions,

2.Submit feedback

🚀 How it Works
1.Prediction
Enter 13 sensor features → model returns predicted class and confidence.

2.Feedback
Engineer reviews the prediction and can correct it.

🖥️ Usage
1. Install dependencies
pip install -r requirements.txt

2. Run FastAPI backend
uvicorn main:app --reload

3. Run Streamlit dashboard
streamlit run streamlit_app.py

📈 Model Results
Test Accuracy: 88%

Model performs well across all classes.

Most errors happen between neighboring classes (e.g., 0↔1, 2↔3).
