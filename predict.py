"""Reusable single-image and GTSRB CSV inference helpers."""
import json
from pathlib import Path
import pandas as pd
import torch
from PIL import Image
import matplotlib.pyplot as plt
from config import CONFIG
from data import build_transforms
from model import TrafficSignCNN

class SignPredictor:
    def __init__(self, checkpoint_path=CONFIG.checkpoint_path,
                 classes_path=CONFIG.classes_path, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        checkpoint_path, classes_path = Path(checkpoint_path), Path(classes_path)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")
        if not classes_path.is_file():
            raise FileNotFoundError(f"Class mapping not found: {classes_path}")
        self.classes = json.loads(classes_path.read_text(encoding="utf-8"))
        self.model = TrafficSignCNN(num_classes=len(self.classes)).to(self.device)
        self.model.load_state_dict(torch.load(checkpoint_path, map_location=self.device, weights_only=True))
        self.model.eval()
        _, self.transform = build_transforms()

    def predict(self, image: Image.Image):
        tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            probabilities = torch.softmax(self.model(tensor), dim=1)[0]
            confidence, index = probabilities.max(dim=0)
        class_index = index.item()
        return {"class_index": class_index, "class_name": self.classes[class_index],
                "confidence": confidence.item(), "probabilities": probabilities.cpu().tolist()}

    def predict_path(self, image_path):
        with Image.open(image_path) as image:
            return self.predict(image)

def predict_from_test(index, predictor=None, base_dir=CONFIG.base_dir, show=True):
    predictor = predictor or SignPredictor()
    frame = pd.read_csv(Path(base_dir) / "Test.csv")
    row = frame.iloc[index]
    image_path = Path(base_dir) / str(row["Path"])
    with Image.open(image_path) as image:
        result = predictor.predict(image)
        print(f"True Class: {row['ClassId']} | Predicted: {result['class_name']} | Confidence: {result['confidence']:.2%}")
        if show:
            plt.imshow(image.convert("RGB"))
            plt.title(f"True: {row['ClassId']} | Predicted: {result['class_name']}")
            plt.axis("off")
            plt.show()
    return result

if __name__ == "__main__":
    frame = pd.read_csv(Path(CONFIG.base_dir) / "Test.csv")
    predictor = SignPredictor()
    for index in frame.sample(min(5, len(frame))).index:
        predict_from_test(index, predictor=predictor)
