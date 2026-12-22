# SignSight

A PyTorch CNN project for German Traffic Sign Recognition (GTSRB), covering 43 classes.

## Structure

```text
SignSight/
├── app/
│   ├── server.py
│   └── index.html
├── assets/classes.json
├── dataset/                 # Place GTSRB Train, Test and Test.csv here
├── docs/TASKS.md
├── models/best_traffic_sign_cnn.pth
├── scripts/
│   ├── evaluate.py
│   └── train.py
├── src/signsight/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── evaluation.py
│   ├── model.py
│   ├── predict.py
│   └── trainer.py
├── tests/test_model.py
├── requirements.txt
└── README.md
```

## Setup

Use Python 3.10+ and install dependencies:

```bash
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset

Expected layout:

```text
dataset/
├── Train/
│   ├── 0/
│   ├── 1/
│   └── ... 42/
├── Test/
└── Test.csv
```

The training folder must contain 43 class folders. Test.csv and its image paths are optional for training and required for standalone evaluation. Environment variables can override paths; see .env.example. Python does not automatically load .env.

## Train

Run from the repository root:

```bash
python scripts/train.py
```

The pipeline performs a stratified train/validation split, applies training augmentation, trains the CNN, saves the best checkpoint to `models/best_traffic_sign_cnn.pth`, and writes the ImageFolder class order to `assets/classes.json`. If the held-out test files exist, it also evaluates them.

## Evaluate an existing checkpoint

Place Test.csv and its referenced images under dataset/, then run:

```bash
python scripts/evaluate.py
```

The confusion matrix is written to `results/confusion_matrix.png`.

## Web interface

After the checkpoint and class mapping are present:

```bash
python app/server.py
```

Open http://127.0.0.1:8000. The server serves `app/index.html` and exposes `POST /predict`.

## Python inference

Add `src` to Python's import path (or install the package in editable mode if packaging is added), then:

```python
from signsight.predict import SignPredictor

predictor = SignPredictor()
result = predictor.predict_path("sample_sign.png")
print(result["class_name"], result["confidence"])
```

## Tests

```bash
python -m unittest discover -s tests -v
```

See [docs/TASKS.md](docs/TASKS.md) for team responsibilities and study topics.
