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
| `app.py` | Python HTTP backend for the HTML image-classification interface. |
| `index.html` | Browser interface for uploading and classifying traffic-sign images. |
| `TASKS.md` | Six-member task distribution and study guide. |
| `tests/` | Lightweight model shape tests. |

## Setup

Use Python 3.10+ in a virtual environment, then install dependencies:

```bash
python -m venv .venv
.venv\\Scripts\\Activate.ps1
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

The training directory must contain 43 class folders. The test loader is optional and is created when `BASE_DIR/Test.csv` exists. Set paths through environment variables or use `.env.example` as a reference. Python does not automatically load `.env`.


## Run evaluation without training

The repository already contains the trained checkpoint (`best_traffic_sign_cnn.pth`)
and its class mapping (`classes.json`). To evaluate it on the official GTSRB
test set, place the test files like this:

```text
dataset/
├── Test.csv
└── Test/
    ├── 00000.png
    ├── 00001.png
    └── ...
```

The `Path` values in `Test.csv` must be relative to `dataset/`, such as
`Test/00000.png`. Then run this command from the repository root:

```bash
python run_evaluation.py
```

This standalone command loads the existing checkpoint and class mapping. It
does not retrain the model and does not require `dataset/Train`. The confusion
matrix is saved to `results/confusion_matrix.png`. See
[`dataset/README.md`](dataset/README.md) for the file placement guide.

## Training pipeline

Run:

```bash
python main.py
```

The pipeline:
1. Creates training and validation datasets with matching class-index mappings.
2. Uses a stratified 80/20 split with `random_state=42` for the training folder.
3. Applies augmentation only to training samples.
4. Trains the CNN with Cross Entropy loss and Adam.
5. Uses ReduceLROnPlateau and early stopping based on validation loss.
6. Saves the best state dictionary to `best_traffic_sign_cnn.pth` by default.
7. Writes the ImageFolder class order to `classes.json`.
8. Evaluates the held-out `Test.csv` data, when available, and saves `results/confusion_matrix.png`.

The test split is not used for checkpoint selection. Test labels are mapped through ImageFolder's class mapping so numeric GTSRB IDs match the model's alphabetical folder indices.

## Configuration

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

## Web interface

Train the model first so that the checkpoint and `classes.json` are available, then start the local web server:

```bash
python app.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser. Choose a PNG, JPG, or WEBP image and select **Classify Image**. The HTML page sends the image to the Python backend, which uses the shared `SignPredictor` to return the predicted class and confidence.

The server uses Python's standard-library HTTP server, so Streamlit is not required.

## Python image prediction

Predict an uploaded or local image directly from Python:

```python
from predict import SignPredictor

predictor = SignPredictor()
result = predictor.predict_path("sample_sign.png")
print(result["class_name"], result["confidence"])
```

## Tests

Run the model shape tests:

```bash
python -m unittest discover -s tests -v
```

For member responsibilities and the required study topics, see [TASKS.md](TASKS.md).
