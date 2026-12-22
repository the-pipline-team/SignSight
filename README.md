# SignSight

SignSight is a PyTorch-based Convolutional Neural Network (CNN) project for German Traffic Sign Recognition (GTSRB), covering 43 traffic-sign classes.

## Project structure

| File | Responsibility |
| --- | --- |
| `main.py` | Entry point that orchestrates data loading, training, and final test evaluation. |
| `config.py` | Central configuration and environment-variable defaults. |
| `data.py` | Image transforms, stratified train/validation split, and optional held-out test loader. |
| `model.py` | Shared `TrafficSignCNN` architecture. |
| `trainer.py` | Training loop, optimizer, scheduler, best-checkpoint saving, and early stopping. |
| `evaluation.py` | Accuracy, classification report, and confusion-matrix export. |
| `predict.py` | Reusable single-image prediction and optional GTSRB CSV helper. |
| `app.py` | Streamlit image-upload interface. |
| `tests/` | Lightweight model shape tests. |

## Setup

Use Python 3.10+ in a virtual environment, then install dependencies:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt
```

## Dataset

Expected GTSRB layout:

```text
dataset/
├── Train/
│   ├── 0/
│   ├── 1/
│   └── ... 42/
├── Test/
│   └── (test images referenced by Test.csv)
└── Test.csv
```

The training directory must contain 43 class folders. The test loader is optional and is created when `BASE_DIR/Test.csv` exists. Set paths through environment variables or copy `.env.example` as a reference; Python does not automatically load `.env`.

Examples:

```bash
# Linux/macOS
export DATA_DIR=/path/to/Train
export BASE_DIR=/path/to/dataset
python main.py
```

```powershell
# Windows PowerShell
$env:DATA_DIR = "D:\\datasets\\GTSRB\\Train"
$env:BASE_DIR = "D:\\datasets\\GTSRB"
python main.py
```

## Training pipeline

Run:

```bash
python main.py
```

The pipeline:
1. Creates training and validation datasets with matching class-index mappings.
2. Uses a stratified 80/20 split (`random_state=42`) for the training folder.
3. Applies augmentation only to training samples.
4. Trains the CNN with Cross Entropy loss and Adam.
5. Uses ReduceLROnPlateau and early stopping based on validation loss.
6. Saves the best state dictionary to `best_traffic_sign_cnn.pth` by default.
7. Writes the ImageFolder class order to `classes.json`.
8. Evaluates the held-out `Test.csv` data, when available, and saves `results/confusion_matrix.png`.

The test split is not used for checkpoint selection. Test labels are mapped through ImageFolder's class mapping so numeric GTSRB IDs match the model's alphabetical folder indices.

### Configuration

| Variable | Default |
| --- | --- |
| `DATA_DIR` | `./dataset/Train` |
| `BASE_DIR` | `./dataset` |
| `CHECKPOINT_PATH` | `./best_traffic_sign_cnn.pth` |
| `CLASSES_PATH` | `./classes.json` |
| `BATCH_SIZE` | `128` |
| `NUM_WORKERS` | `2` |
| `EPOCHS` | `30` |
| `LEARNING_RATE` | `0.001` |

## Image prediction

Predict an uploaded/local image from Python:

```python
from predict import SignPredictor

predictor = SignPredictor()
result = predictor.predict_path("sample_sign.png")
print(result["class_name"], result["confidence"])
```

Launch the Streamlit interface:

```bash
streamlit run app.py
```

The app expects a trained checkpoint and `classes.json` to be present.

## Tests

Run the model shape tests:

```bash
python -m unittest discover -s tests -v
```

## Notes

- The shared model definition keeps training and inference architectures in sync and retains the original layer names for checkpoint compatibility.
- Do not commit private datasets, virtual environments, or generated evaluation artifacts.
- For reproducible comparisons, keep the same class-folder structure and preprocessing settings.
