# main.py
import os
import socket
import sqlite3
import threading
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, RedirectResponse

# ---------------------------
# CONFIG
# ---------------------------
DB_FILE = "rockburst_app.db"

# ---------------------------
# DATABASE INIT
# ---------------------------
def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("""
    CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        event_id TEXT,
        input_json TEXT,
        prediction TEXT,
        confidence REAL,
        timestamp TEXT
    )
    """)
    c.execute("""
    CREATE TABLE IF NOT EXISTS feedback (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        prediction_id INTEGER,
        event_id TEXT,
        predicted_class TEXT,
        engineer_class TEXT,
        confidence REAL,
        comments TEXT,
        timestamp TEXT,
        FOREIGN KEY (prediction_id) REFERENCES predictions(id)
    )
    """)
    conn.commit()
    conn.close()

init_db()

# ---------------------------
# MODEL CLASSES (exact)
# ---------------------------
class AttentionModule(torch.nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.W = torch.nn.Linear(hidden_dim, hidden_dim)
        self.u = torch.nn.Linear(hidden_dim, 1, bias=False)
    def forward(self, inputs):
        v = torch.tanh(self.W(inputs))
        vu = self.u(v).squeeze(-1)
        a = torch.softmax(vu, dim=1)
        out = torch.sum(inputs * a.unsqueeze(-1), dim=1)
        return out, a

class CNN_BiGRU_Attn(torch.nn.Module):
    def __init__(self, n_features, conv_channels=48, gru_hidden=48, n_classes=4, dropout=0.4):
        super().__init__()
        self.conv1 = torch.nn.Conv1d(n_features, conv_channels, kernel_size=1)
        self.bn1 = torch.nn.BatchNorm1d(conv_channels)
        self.relu = torch.nn.ReLU()
        self.bigru = torch.nn.GRU(conv_channels, gru_hidden, batch_first=True, bidirectional=True)
        self.att = AttentionModule(gru_hidden*2)
        self.fc = torch.nn.Sequential(
            torch.nn.Linear(gru_hidden*2, 64),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(64, n_classes)
        )
    def forward(self, x):
        x = self.conv1(x.transpose(1,2))
        x = self.bn1(x)
        x = self.relu(x)
        x = x.transpose(1,2)
        out, _ = self.bigru(x)
        att_out, _ = self.att(out)
        logits = self.fc(att_out)
        return logits

# ---------------------------
# LOAD SCALER, LABEL_ENCODER, MODEL
# (Make sure these files are in the same folder)
# ---------------------------
print("Loading model artifacts...")
scaler = joblib.load('scaler (1).pkl')
label_encoder = joblib.load('label_encoder.pkl')
model = CNN_BiGRU_Attn(n_features=13)
model.load_state_dict(torch.load('final_cnn_bi_gru_attn.pt', map_location='cpu'))
model.eval()
print("Model loaded.")

# ---------------------------
# FASTAPI APP (your endpoints preserved)
# ---------------------------
app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"])

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Rockburst API</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; }
        .endpoint { background: #f5f5f5; padding: 15px; margin-bottom: 20px; border-radius: 5px; }
        pre { background: #eee; padding: 10px; border-radius: 3px; }
        form { margin: 10px 0; }
        input, textarea { margin: 5px 0; width: 100%; padding: 8px; }
        button { background: #4CAF50; color: white; padding: 10px 15px; border: none; cursor: pointer; }
    </style>
</head>
<body>
    <h1>Rockburst Prediction API</h1>
    <div class="endpoint">
        <h2>GET /</h2>
        <p>API status</p>
        <a href="/">Try it</a>
    </div>
    <div class="endpoint">
        <h2>POST /predict</h2>
        <p>Make a prediction</p>
        <form action="/predict-form" method="post">
            <button type="submit">Test Prediction</button>
        </form>
    </div>
    <div class="endpoint">
        <h2>POST /feedback</h2>
        <p>Submit feedback</p>
        <form action="/feedback-form" method="post">
            <input type="text" name="event_id" placeholder="Event ID" value="RB_TEST_001">
            <input type="text" name="predicted_class" placeholder="Predicted Class" value="III">
            <input type="text" name="engineer_class" placeholder="Engineer Class" value="II">
            <input type="number" step="0.01" name="confidence" placeholder="Confidence" value="0.85">
            <textarea name="comments" placeholder="Comments">Test feedback submission</textarea>
            <button type="submit">Submit Feedback</button>
        </form>
    </div>
    <div class="endpoint">
        <h2>GET /feedback/list</h2>
        <p>View all feedback</p>
        <a href="/feedback/list">View Feedback</a>
    </div>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return HTML_TEMPLATE

@app.post("/predict")
async def predict_api(input_data: dict):
    try:
        features = pd.DataFrame([input_data])
        features = features.drop(columns=['event_id'], errors='ignore')
        features_scaled = scaler.transform(features)
        features_tensor = torch.tensor(features_scaled, dtype=torch.float32).unsqueeze(1)
        with torch.no_grad():
            logits = model(features_tensor)
            probs = torch.softmax(logits, dim=1).numpy()[0]
            pred_class = label_encoder.inverse_transform([np.argmax(probs)])[0]
            conf = float(probs.max())

        # Save prediction to DB
        conn = sqlite3.connect(DB_FILE)
        c = conn.cursor()
        c.execute(
            "INSERT INTO predictions (event_id, input_json, prediction, confidence, timestamp) VALUES (?, ?, ?, ?, ?)",
            (
                input_data.get("event_id"),
                str(input_data),
                str(pred_class),
                conf,
                datetime.utcnow().isoformat()
            )
        )
        pred_id = c.lastrowid
        conn.commit()
        conn.close()

        return {
            "prediction": pred_class,
            "confidence": conf,
            "prediction_id": pred_id
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/predict-form")
async def predict_form(request: Request):
    test_data = {
        "event_id": "RB_TEST_001",
        "depth": 750.0,
        "compressive_strength": 120.5,
        "tensile_strength": 10.2,
        "tangential_stress": 85.3,
        "brittleness_ratio": 2.8,
        "elastic_strain_energy": 3.1,
        "density": 2.7,
        "signal_energy": 4500,
        "event_duration": 0.5,
        "dominant_frequency": 120,
        "signal_rms": 0.8,
        "seismic_event_rate": 0.0045,
        "peak_ground_acceleration": 0.75
    }
    result = await predict_api(test_data)
    return HTMLResponse(f"""
        <h1>Prediction Result</h1>
        <p><strong>Prediction:</strong> {result['prediction']}</p>
        <p><strong>Confidence:</strong> {result['confidence']:.2f}</p>
        <p><strong>Prediction ID:</strong> {result.get('prediction_id')}</p>
        <p><strong>Test Data:</strong></p>
        <pre>{test_data}</pre>
        <a href="/">Back to Home</a>
    """)

@app.post("/feedback")
async def feedback_api(feedback: dict):
    feedback_record = dict(feedback)
    feedback_record["timestamp"] = datetime.utcnow().isoformat()

    # Insert into SQLite
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    pred_id = feedback_record.get("prediction_id")
    event_id = feedback_record.get("event_id")
    predicted_class = feedback_record.get("predicted_class")
    engineer_class = feedback_record.get("engineer_class")
    conf = feedback_record.get("confidence")
    comments = feedback_record.get("comments", "")

    c.execute(
        "INSERT INTO feedback (prediction_id, event_id, predicted_class, engineer_class, confidence, comments, timestamp) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (pred_id, event_id, predicted_class, engineer_class, conf, comments, feedback_record["timestamp"])
    )
    conn.commit()
    conn.close()

    return {"status": "success"}

@app.post("/feedback-form")
async def feedback_form(
    request: Request,
    event_id: str = Form(...),
    predicted_class: str = Form(...),
    engineer_class: str = Form(...),
    confidence: float = Form(...),
    comments: str = Form("")
):
    feedback = {
        "event_id": event_id,
        "predicted_class": predicted_class,
        "engineer_class": engineer_class,
        "confidence": confidence,
        "comments": comments,
        "timestamp": datetime.utcnow().isoformat()
    }

    # insert into DB
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute(
        "INSERT INTO feedback (prediction_id, event_id, predicted_class, engineer_class, confidence, comments, timestamp) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (None, event_id, predicted_class, engineer_class, confidence, comments, feedback["timestamp"])
    )
    conn.commit()
    conn.close()

    return RedirectResponse(url="/feedback/list", status_code=303)

@app.get("/feedback/list", response_class=HTMLResponse)
async def list_feedback(request: Request):
    feedback_html = "<h1>All Feedback</h1>"
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT id, prediction_id, event_id, predicted_class, engineer_class, confidence, comments, timestamp FROM feedback ORDER BY id DESC")
    rows = c.fetchall()
    conn.close()
    for i, row in enumerate(rows, 1):
        fid, pid, ev, pc, ec, conf, cm, ts = row
        feedback_html += f"""
        <div style="margin-bottom:20px; padding:10px; background:#f0f0f0">
            <h3>Feedback #{fid}</h3>
            <pre>prediction_id: {pid}\nevent_id: {ev}\npredicted_class: {pc}\nengineer_class: {ec}\nconfidence: {conf}\ncomments: {cm}\ntimestamp: {ts}</pre>
        </div>
        """
    feedback_html += '<a href="/">Back to Home</a>'
    return HTMLResponse(feedback_html)

# ---------------------------
# RUN (no ngrok) - local friendly
# ---------------------------
if __name__ == "__main__":
    # optional: set port, default 8000
    port = 8000
    print(f"Starting FastAPI on http://127.0.0.1:{port}")
    uvicorn.run(app, host="127.0.0.1", port=port)
