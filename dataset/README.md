# Test dataset placement

Copy the official GTSRB `Test.csv` file into this folder:

```text
SignSight/
├── best_traffic_sign_cnn.pth
├── classes.json
├── run_evaluation.py
└── dataset/
    ├── README.md
    ├── Test.csv
    └── Test/
        ├── 00000.png
        ├── 00001.png
        └── ...
```

The image paths in the `Path` column of `Test.csv` must be relative to this
`dataset/` folder (for example, `Test/00000.png`). Keep the image files in
the matching locations. Do not put `Test.csv` inside the `Test/` images folder.

After copying the CSV and its referenced images, run this from the repository
root:

```bash
python run_evaluation.py
```

The evaluation runner uses the checkpoint and class mapping already stored in
the repository. It does not retrain the model and does not require the training
images under `dataset/Train`.
