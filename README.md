# SignSight

SignSight is a PyTorch-based Convolutional Neural Network (CNN) project for German Traffic Sign Recognition (GTSRB), covering 43 traffic-sign classes.

## Project structure

```text
SignSight/
├── assets/
│   └── classes.json
├── dataset/
│   ├── Train/                 # Training images (not committed)
│   ├── Test/                  # Test images (not committed)
│   ├── Test.csv               # Test labels (not committed)
│   └── README.md
├── docs/
│   └── TASKS.md
├── models/
│   └── best_traffic_sign_cnn.pth
├── tests/
│   └── test_model.py
├── web/
│   └── index.html
├── app.py
├── config.py
├── data.py
├── evaluation.py
├── main.py
├── model.py
├── predict.py
├── run_evaluation.py
├── trainer.py
├── requirements.txt
└── README.md
```

Python modules remain at the repository root so the existing module imports stay simple and the data-processing and evaluation task implementations remain unchanged. Runtime assets are grouped into `assets/`, `models/`, and `web/`.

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

The training directory must contain 43 class folders. The test loader is optional and is created when `dataset/Test.csv` exists. Paths can be overridden with environment variables; see `.env.example`. Python does not automatically load `.env`.

## Run evaluation without training

The repository contains the trained checkpoint at `models/best_traffic_sign_cnn.pth`
and its class mapping at `assets/classes.json`. To evaluate it on the official GTSRB
test set, place the test files in `dataset/`:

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

This command loads the existing checkpoint and class mapping. It does not
retrain the model and does not require `dataset/Train`. The confusion matrix
is saved to `results/confusion_matrix.png`. See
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
6. Saves the best state dictionary to `models/best_traffic_sign_cnn.pth` by default.
7. Writes the ImageFolder class order to `assets/classes.json`.
8. Evaluates the held-out `Test.csv` data, when available, and saves `results/confusion_matrix.png`.

The test split is not used for checkpoint selection. Test labels are mapped through ImageFolder's class mapping so numeric GTSRB IDs match the model's alphabetical folder indices.

## Configuration

| Variable | Default |
| --- | --- |
| `DATA_DIR` | `dataset/Train` |
| `BASE_DIR` | `dataset` |
| `CHECKPOINT_PATH` | `models/best_traffic_sign_cnn.pth` |
| `CLASSES_PATH` | `assets/classes.json` |
| `BATCH_SIZE` | `128` |
| `NUM_WORKERS` | `2` |
| `EPOCHS` | `30` |
| `LEARNING_RATE` | `0.001` |

## Web interface

Train the model first so that the checkpoint and class mapping are available,
then start the local web server:

```bash
python app.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser. Choose a PNG, JPG, or WEBP image and select **Classify Image**. The HTML page in `web/index.html` sends the image to the Python backend, which uses the shared `SignPredictor` to return the predicted class and confidence.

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

For member responsibilities and the required study topics, see [`docs/TASKS.md`](docs/TASKS.md).
