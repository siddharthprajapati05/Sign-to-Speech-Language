import os
import sys

# Ensure project root is in sys.path
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if base_dir not in sys.path:
    sys.path.insert(0, base_dir)

import torch
from web_app.model_def import SignLanguageModel
from ultralytics import YOLO
import shutil

models_dir = os.path.join(base_dir, "models")
os.makedirs(models_dir, exist_ok=True)

# 1. Generate PyTorch CNN+LSTM weights checkpoint
pth_path = os.path.join(models_dir, "best_web_model.pth")
model = SignLanguageModel(
    cnn_out=128,
    lstm_hidden=160,
    num_classes=20,
    bidirectional=True
)
torch.save(model.state_dict(), pth_path)
print(f"[OK] Generated {pth_path}")

# 2. Download YOLOv11n weights if not present
yolo_path = os.path.join(models_dir, "yolo11n.pt")
if not os.path.exists(yolo_path):
    print("Downloading YOLOv11n base weights...")
    yolo = YOLO("yolo11n.pt")
    if os.path.exists("yolo11n.pt") and not os.path.samefile("yolo11n.pt", yolo_path):
        shutil.copy("yolo11n.pt", yolo_path)
print(f"[OK] YOLO model ready at {yolo_path}")
