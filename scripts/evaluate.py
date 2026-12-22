"""Evaluate the saved SignSight checkpoint without retraining."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import json
import torch
from torch.utils.data import DataLoader
from signsight.config import CONFIG
from signsight.data import TrafficSignTestDataset, build_transforms
from signsight.evaluation import evaluate_model
from signsight.model import TrafficSignCNN

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_csv = CONFIG.base_dir / "Test.csv"
    if not test_csv.is_file():
        raise FileNotFoundError(f"Test.csv was not found at: {test_csv}")
    if not CONFIG.checkpoint_path.is_file():
        raise FileNotFoundError(f"Model checkpoint was not found: {CONFIG.checkpoint_path}")
    if not CONFIG.classes_path.is_file():
        raise FileNotFoundError(f"Class mapping was not found: {CONFIG.classes_path}")
    class_names = json.loads(CONFIG.classes_path.read_text(encoding="utf-8"))
    class_to_idx = {str(int(name)): index for index, name in enumerate(class_names)}
    _, transform = build_transforms()
    dataset = TrafficSignTestDataset(test_csv, transform, class_to_idx)
    loader = DataLoader(dataset, batch_size=CONFIG.batch_size, shuffle=False,
        num_workers=CONFIG.num_workers, pin_memory=torch.cuda.is_available(),
        persistent_workers=CONFIG.num_workers > 0)
    model = TrafficSignCNN(num_classes=len(class_names)).to(device)
    model.load_state_dict(torch.load(CONFIG.checkpoint_path, map_location=device, weights_only=True))
    results = evaluate_model(model, loader, device, class_names=class_names)
    print(f"Evaluation accuracy: {results['accuracy'] * 100:.2f}%")
    print("Classification report:")
    for name, metrics in results["classification_report"].items():
        if isinstance(metrics, dict):
            print(f"{name}: precision={metrics['precision']:.4f}, recall={metrics['recall']:.4f}, f1-score={metrics['f1-score']:.4f}, support={int(metrics['support'])}")
    print(f"Confusion matrix saved to: {Path('results') / 'confusion_matrix.png'}")

if __name__ == "__main__":
    main()
