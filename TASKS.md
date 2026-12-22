# SignSight Team Tasks and Study Guide

## Project overview

SignSight is a German Traffic Sign Recognition project built with PyTorch. The system receives traffic-sign images, preprocesses them, predicts one of 43 classes using a Convolutional Neural Network, and evaluates the predictions.

The work is divided across six members. Each member owns a clear module, understands its inputs and outputs, and can explain how their module connects to the full pipeline.

## Member 1 — Team Leader and Pipeline Integration

**Owner:** Gasser  
**Main file:** `main.py`  
**Supporting files:** `config.py`, integration across all modules

### Tasks
- Own the main execution flow and keep `main.py` as the single training entry point.
- Connect data loading, model creation, training, class-map saving, and final evaluation.
- Confirm that all modules use the same configuration and class ordering.
- Review team pull requests and resolve integration conflicts.
- Run the complete project and verify that training, checkpoint saving, and evaluation work together.
- Coordinate task status and ensure each member can explain their contribution.

### What to study
- Python imports, modules, functions, and project structure.
- How a Python program starts through `if __name__ == "__main__"`.
- PyTorch device selection: CPU, CUDA, `torch.device`, and moving models and tensors with `.to(device)`.
- The full machine-learning workflow: dataset, model, loss, optimizer, training, validation, testing, and inference.
- Configuration management with environment variables.
- How model checkpoints and JSON class mappings are saved and loaded.
- How to read stack traces and debug integration errors.

### Must be able to explain
- What happens from running `python main.py` until the final test metrics are printed.
- Why training, validation, and test data have different roles.
- Why the test set must not be used for early stopping or model selection.
- How data, model, trainer, and evaluator communicate.

### Deliverables
- Working `main.py` integration.
- Verified project execution.
- Final integration checklist and review of all member contributions.

---

## Member 2 — Data Processing and Dataset Preparation

**Main file:** `data.py`

### Tasks
- Load the GTSRB training images using `torchvision.datasets.ImageFolder`.
- Build the training and evaluation image transformations.
- Create a stratified training/validation split.
- Create the PyTorch DataLoaders.
- Load the official test images and labels from `Test.csv` when available.
- Ensure test labels are converted using the same class-index mapping as ImageFolder.
- Check image loading, RGB conversion, image dimensions, and missing files.

### What to study
- Dataset and data-loader concepts in machine learning.
- PyTorch `Dataset`, `DataLoader`, and `Subset`.
- `ImageFolder` and how folder names become class labels.
- Image preprocessing: resize, RGB, tensor conversion, and normalization.
- Data augmentation: `RandomRotation`, `RandomAffine`, `ColorJitter`, and `RandomErasing`.
- The difference between training transforms and evaluation transforms.
- Train/validation splitting and stratified sampling.
- Batch size, shuffling, workers, and pin memory.
- CSV loading with pandas and image loading with Pillow.

### Must be able to explain
- Why images need to have a fixed size before batching.
- Why augmentation is applied to training data but not validation or test data.
- What normalization does and why it is used.
- What stratification means and why it matters for class distribution.
- What a batch is and how DataLoader produces it.
- Why ImageFolder's alphabetical class ordering can differ from numeric GTSRB IDs.

### Deliverables
- Reliable data-loading functions in `data.py`.
- Correct train, validation, and optional test loaders.
- Verified class-index mapping.

---

## Member 3 — CNN Model Architecture

**Main file:** `model.py`

### Tasks
- Own the `TrafficSignCNN` class.
- Understand and maintain the convolutional feature-extraction layers.
- Maintain the classifier that maps extracted features to 43 class scores.
- Check input and output tensor dimensions.
- Keep the architecture compatible with the saved model checkpoint.
- Coordinate architecture changes with the training and inference owners.

### What to study
- Neural networks and the role of layers, weights, and biases.
- PyTorch `nn.Module` and the purpose of `super().__init__()`.
- `nn.Conv2d`: input channels, output channels, kernel size, padding, and stride.
- Feature maps and how convolution extracts image patterns.
- `nn.BatchNorm2d` and its role in stabilizing training.
- ReLU activation and non-linearity.
- `nn.MaxPool2d` and spatial downsampling.
- `nn.Flatten` and converting feature maps into a vector.
- Fully connected layers using `nn.Linear`.
- Dropout and overfitting.
- Tensor shapes and the NCHW image format.
- Forward propagation and logits.

### Must be able to explain
- Why the first convolution receives three channels.
- What changes when the number of output channels increases.
- How a 64×64 image becomes smaller after three 2×2 pooling operations.
- Why the first fully connected layer receives 128 × 8 × 8 features.
- Why the final layer has 43 outputs.
- Why the model returns logits instead of applying softmax during training.

### Deliverables
- A working and documented-by-understanding `TrafficSignCNN` implementation.
- Verified output shape of `[batch_size, 43]`.
- Confirmation that the model can load the existing checkpoint.

---

## Member 4 — Model Training

**Main file:** `trainer.py`

### Tasks
- Own the training and validation loops.
- Implement the forward pass, loss calculation, backpropagation, and optimizer step.
- Track training loss, validation loss, and validation accuracy.
- Configure the optimizer and learning-rate scheduler.
- Save the best model checkpoint.
- Implement early stopping.
- Reload the best checkpoint before returning the trained model.

### What to study
- Training loop structure in PyTorch.
- Difference between forward propagation and backpropagation.
- Loss functions and `nn.CrossEntropyLoss`.
- Why classification labels are integer class indices.
- Optimizers and the role of Adam.
- Learning rate and weight decay.
- `optimizer.zero_grad()`, `loss.backward()`, and `optimizer.step()`.
- Epochs, batches, and iterations.
- `model.train()` versus `model.eval()`.
- `torch.no_grad()` and `torch.inference_mode()`.
- Validation loss and validation accuracy.
- Learning-rate scheduling with `ReduceLROnPlateau`.
- Early stopping and checkpoint saving/loading.

### Must be able to explain
- What happens in one training iteration.
- What gradients represent and why they are calculated.
- Why gradients are cleared before each batch.
- How Adam updates model parameters.
- Why validation is performed after each epoch.
- Why the best checkpoint is selected using validation loss.
- How early stopping avoids unnecessary training.

### Deliverables
- Working `train_model` function.
- Best checkpoint saved at the configured path.
- Training history containing loss and validation accuracy.

---

## Member 5 — Evaluation and Performance Analysis

**Main file:** `evaluation.py`

### Tasks
- Evaluate the trained model on the held-out test loader.
- Collect predictions and true labels.
- Calculate accuracy and the classification report.
- Generate and save the confusion matrix.
- Identify classes with weak performance and common misclassifications.
- Report evaluation results clearly to the team.

### What to study
- Difference between validation and final test evaluation.
- Classification accuracy and its limitations.
- Precision, recall, and F1-score.
- Macro average, weighted average, and support.
- True positives, true negatives, false positives, and false negatives.
- Confusion matrices and how to interpret their rows and columns.
- Multiclass classification metrics.
- Scikit-learn metrics: `accuracy_score`, `classification_report`, and `confusion_matrix`.
- Why an imbalanced dataset can make accuracy misleading.

### Must be able to explain
- How accuracy is calculated.
- Difference between precision and recall.
- What an F1-score represents.
- How to identify a class the model frequently confuses with another.
- Why test results should represent the final model's generalization performance.
- Why labels and predictions must use the exact same class-index mapping.

### Deliverables
- Working `evaluate_model` function.
- Accuracy and per-class classification report.
- Saved `results/confusion_matrix.png`.
- Short summary of the model's strengths and weaknesses.

---

## Member 6 — Inference and User Interface

**Main files:** `predict.py`, `app.py`

### Tasks
- Implement reusable model loading through `SignPredictor`.
- Load the saved checkpoint and class mapping.
- Apply the same evaluation preprocessing used during training.
- Accept a PIL image or image path and return the predicted class and confidence.
- Maintain the optional helper for predictions from the GTSRB test CSV.
- Build the HTML/CSS/JavaScript interface in `index.html` for image upload, preview, prediction, and confidence display.
- Implement the Python HTTP backend in `app.py` using `http.server` and `ThreadingHTTPServer`.
- Serve `index.html` from the backend and expose a `POST /predict` endpoint for image classification.
- Send the selected image from the browser to `/predict` with the JavaScript Fetch API and handle the JSON response.
- Validate uploaded file types and sizes, and return useful HTTP error responses for invalid images or missing model files.
- Keep the loaded `SignPredictor` instance reusable across requests instead of loading the checkpoint for every prediction.

### What to study
- Difference between training and inference.
- Loading model weights using `load_state_dict`.
- Difference between a model's logits and probabilities.
- Softmax and confidence scores.
- `model.eval()` and `torch.inference_mode()`.
- Image handling with Pillow.
- Why inference preprocessing must match evaluation preprocessing.
- Mapping predicted indices back to class names.
- HTML forms and file inputs, CSS layout and responsive styling, and JavaScript events.
- Browser `fetch()` requests, HTTP methods and status codes, JSON responses, and sending image files in a request body.
- Python `http.server`, `BaseHTTPRequestHandler`, `ThreadingHTTPServer`, request routing, and response headers.
- Loading a model once and reusing a shared predictor instance in a long-running server.
- Exception handling, file validation, upload-size limits, and user-facing error messages.

### Must be able to explain
- What happens from selecting an image in `index.html` until the prediction is displayed.
- How JavaScript sends the image to the `POST /predict` endpoint and reads the JSON response.
- How the Python backend validates and decodes the uploaded image before calling `SignPredictor`.
- How the image is transformed before entering the model.
- Why softmax is used to display class probabilities.
- How the predicted index becomes a traffic-sign class name.
- Why the server keeps one loaded predictor instance and reuses it across requests.
- How HTTP errors and invalid uploads are reported to the browser.
- Why inference must not use random training augmentation.

### Deliverables
- Reusable `SignPredictor` class.
- Working prediction from an image.
- `index.html` with responsive upload, image preview, classify, clear, and result states.
- `app.py` serving the HTML page and handling `POST /predict` requests.
- End-to-end browser-to-model prediction flow with clear error handling.

---

## Shared integration contract

All members must follow these rules so the modules work together:

1. Input images are RGB and resized to 64 × 64.
2. Evaluation and inference use the same deterministic normalization transform.
3. The model receives tensors shaped as `[batch_size, 3, 64, 64]`.
4. The model returns 43 raw class scores, shaped as `[batch_size, 43]`.
5. Class indices must always follow the order saved in `classes.json`.
6. The training and validation split comes from the training folder only.
7. The held-out test set is used for final evaluation, not checkpoint selection.
8. The checkpoint path and dataset paths are controlled through `config.py`.
9. Do not rename model layers or change tensor dimensions without coordinating with the inference owner and checking checkpoint compatibility.
10. The web interface sends images to the Python backend; model loading and inference remain in `SignPredictor`, not in browser JavaScript.
11. The backend serves the interface and prediction endpoint from the same local origin, so no separate frontend server or CORS configuration is required for the default setup.
12. Each member should test their module independently before integration.

## Suggested team workflow

- Each member works on the assigned file or module and avoids editing another member's ownership without coordination.
- Agree on function names, arguments, return values, and tensor shapes before changing interfaces.
- Share a small test or example demonstrating that the module works.
- The team leader reviews changes and integrates the modules through `main.py`.
- After integration, run the model tests, a complete training run, final test evaluation, and the HTML interface using `python app.py`.
- Every member should understand the complete pipeline, not only their own file.

## Final checklist

- [ ] Data loads and class indices are correct.
- [ ] Model accepts 64 × 64 RGB batches and returns 43 scores.
- [ ] Training and validation run without errors.
- [ ] Best checkpoint is saved and can be loaded.
- [ ] Test evaluation reports metrics and saves the confusion matrix.
- [ ] A single image can be classified through `SignPredictor`.
- [ ] `python app.py` starts the local HTTP server and serves `index.html`.
- [ ] The HTML interface can upload an accepted image and display the predicted class and confidence.
- [ ] Invalid uploads and missing model files produce clear error messages.
- [ ] All six members can explain the pipeline and their assigned concepts.
