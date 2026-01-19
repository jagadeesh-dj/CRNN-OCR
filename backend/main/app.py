import io
from fastapi import FastAPI, UploadFile, File, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import onnxruntime as ort
from fastapi.staticfiles import StaticFiles

from backend.main.core.ocr import run_ocr
from backend.main.core.models import load_models_on_startup

app = FastAPI(title="OCR API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def startup_event():
    await load_models_on_startup()

@app.post("/predict/image", tags=["Image Prediction"])
async def predict_image(file: UploadFile = File(...)):
    image = Image.open(io.BytesIO(await file.read())).convert("RGB")
    ort_session = ort.InferenceSession("./backend/models/model.onnx")
    return run_ocr(image, ort_session)

# Serve React (Removed in favor of Streamlit)
# app.mount(
#     "/", 
#     StaticFiles(directory="frontend", html=True),
#     name="react"
# )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)