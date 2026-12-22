"""Run SignSight evaluation on the held-out test set without retraining."""
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from config import CONFIG
from data import TrafficSignTestDataset, build_transforms
from evaluation import evaluate_model
from model import TrafficSignCNN


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    test_csv = CONFIG.base_dir / "Test.csv"
    if not test_csv.is_file():
        raise FileNotFoundError(
            f"Test.csv was not found at: {test_csv}\n"
            "Put Test.csv inside the dataset folder. Image paths in its "
            "Path column must be relative to that same dataset folder."
        )

    if not CONFIG.checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Model checkpoint was not found: {CONFIG.checkpoint_path}"
        )

    if not CONFIG.classes_path.is_file():
        raise FileNotFoundError(
            f"Class mapping was not found: {CONFIG.classes_path}"
        )

    class_names = json.loads(CONFIG.classes_path.read_text(encoding="utf-8"))
    class_to_idx = {
        str(int(class_name)): index
        for index, class_name in enumerate(class_names)
    }

    _, evaluation_transform = build_transforms()
    test_dataset = TrafficSignTestDataset(
        csv_path=test_csv,
        transform=evaluation_transform,
        class_to_idx=class_to_idx,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=CONFIG.batch_size,
        shuffle=False,
        num_workers=CONFIG.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=CONFIG.num_workers > 0,
    )

    model = TrafficSignCNN(num_classes=len(class_names)).to(device)
    state_dict = torch.load(
        CONFIG.checkpoint_path,
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(state_dict)

    results = evaluate_model(
        model=model,
        data_loader=test_loader,
        device=device,
        class_names=class_names,
    )

    print(f"Evaluation accuracy: {results['accuracy'] * 100:.2f}%")
    print("Classification report:")
    for class_name, metrics in results["classification_report"].items():
        if isinstance(metrics, dict):
            print(
                f"{class_name}: "
                f"precision={metrics['precision']:.4f}, "
                f"recall={metrics['recall']:.4f}, "
                f"f1-score={metrics['f1-score']:.4f}, "
                f"support={int(metrics['support'])}"
            )

    print(f"Confusion matrix saved to: {Path('results') / 'confusion_matrix.png'}")


if __name__ == "__main__":
    main()
