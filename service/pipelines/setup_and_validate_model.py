import os
from ultralytics import YOLO

def load_model():
    model_path = os.path.join(os.path.dirname(__file__), "..", "..", "model", "best.pt")
    print(f"✅ Loading YOLO model from: {model_path}")
    model = YOLO(model_path)
    return model
