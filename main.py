from fastapi import FastAPI, File, UploadFile, HTTPException
from ultralytics import YOLO
from PIL import Image
import io
import json

app = FastAPI()

# Load the model (Ensure 'best.pt' is in the detected folder or root)
# If you haven't trained it, download the .pt file from the repo releases or use a standard one
try:
    model = YOLO("best.pt") 
except Exception as e:
    print(f"Error loading model: {e}")
    # Fallback to standard yolov8n just to keep container alive if file is missing
    model = YOLO("yolov8n.pt") 

@app.get("/")
def read_root():
    return {"status": "Model is running"}

@app.post("/detect")
async def detect_objects(file: UploadFile = File(...)):
    # 1. Validate Image
    if file.content_type not in ["image/jpeg", "image/png"]:
        raise HTTPException(status_code=400, detail="Invalid file type")

    # 2. Read Image
    image_data = await file.read()
    image = Image.open(io.BytesIO(image_data))

    # 3. Run Inference
    results = model(image)

    # 4. Process Results
    detections = []
    for result in results:
        for box in result.boxes:
            detections.append({
                "class": model.names[int(box.cls)],
                "confidence": float(box.conf),
                "bbox": {
                    "x_min": float(box.xyxy[0][0]),
                    "y_min": float(box.xyxy[0][1]),
                    "x_max": float(box.xyxy[0][2]),
                    "y_max": float(box.xyxy[0][3]),
                }
            })

    return {"detections": detections}
