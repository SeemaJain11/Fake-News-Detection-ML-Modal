# app.py
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import joblib
from src.preprocess import preprocess_text

app = FastAPI(title="Fake News Detection")

# Model load
pipe = joblib.load("models/pipeline.joblib")
print("Model loaded successfully!")

templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/predict")
async def predict(request: Request):
    data = await request.json()
    text = data.get("text", "").strip()
    
    if not text:
        return {"label": 0, "confidence": 50}
    
    cleaned = preprocess_text(text)
    pred = int(pipe.predict([cleaned])[0])
    probs = pipe.predict_proba([cleaned])[0]
    confidence = round(max(probs) * 100, 2)
    
    return {
        "label": pred,           # 1 = REAL, 0 = FAKE
        "confidence": confidence
    }
    