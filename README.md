# Food-101 Classifier: Multi-GPU Training and Containerized Serving

PDC Assignment 2, Part I
Student: Urwa Hassan (FA23-BCS-102)

A ResNet-50 (ImageNet-pretrained) fine-tuned on Food-101 (101 classes) using two Tesla T4 GPUs on Kaggle, served by a Flask app inside a Docker container on an AWS EC2 instance.

## Results

| Item | Value |
|---|---|
| Top-1 accuracy on `test.txt` (last epoch) | 0.8016 |
| Epochs | 18 |
| Training time (2 x T4) | 19.4 minutes |
| One epoch on 1 GPU | 114.2 s |
| One epoch on 2 GPUs | 60.1 s |
| Speedup | 1.90x |
| Training resolution | 160 px random crops from 176 px cached images |

Timing numbers are in `timing.json`, and the values served by the app are in `metrics.json`.

## Endpoints

`GET /accuracy` returns the contents of `metrics.json`:

```json
{"accuracy": 0.8016, "gpus": 2, "model_version": "build-1",
 "student_id": "FA23-BCS-102", "train_minutes": 19.4, "trained_on_batch": "none"}
```

`POST /predict` takes a multipart upload with the file in the field `image`:

```
curl -X POST -F "image=@pizza.jpg" http://<host>:8000/predict
-> {"label": "pizza", "confidence": 0.547}
```

`GET /` serves a small web page that calls both endpoints.

## Docker image

Public image on Docker Hub: `awruu/fa23-bcs-102-food101:build-1`

```
docker run -d --restart unless-stopped -p 8000:8000 --name food awruu/fa23-bcs-102-food101:build-1
```

Deployed on an AWS EC2 instance (Ubuntu 24.04, 4 GB RAM) at `http://44.211.198.252:8000`. This address is valid only while the instance is running, and it may change if the instance is stopped and started.

## Data split

The Food-101 images stay on Kaggle (`dansbecker/food-101`) and are not stored in this repository. The repo lists image IDs only:

- `train.txt`: 70,700 images (70%, stratified, seeded from `config.json`)
- `test.txt`: 20,200 images (20%)
- The remaining 10% is reserved by the instructor and was never used.

## Files

| File | Purpose |
|---|---|
| `pdc-lab.ipynb` | Kaggle notebook: split, image cache, 1 GPU vs 2 GPU timing, full training |
| `train.py` | Training script using DistributedDataParallel, launched with `torchrun` |
| `app.py` | Flask app with `/`, `/accuracy` and `/predict` |
| `index.html` | Simple web page served at `/` |
| `Dockerfile` | Builds the serving image (CPU-only PyTorch, gunicorn) |
| `requirements.txt` | Python packages for the app (torch and torchvision are left out on purpose, because the Dockerfile installs the CPU builds separately; install them yourself to run locally) |
| `classes.json` | Class names in the order the model outputs them |
| `metrics.json` | Values reported by `/accuracy` |
| `timing.json` | 1 GPU vs 2 GPU epoch times |
| `config.json` | Per-student settings (seed, split fractions) |
| `train.txt`, `test.txt` | Image ID lists |

`model.pth` (the trained weights, about 90 MB) is not stored in this repository. It is packaged inside the Docker image.

## How it was trained

1. Run the split with the instructor's `split.py` and `config.json`.
2. Read every image once, resize and center-crop it to 176 px, and cache the pixels as uint8 arrays. This removes slow JPEG decoding from the training loop.
3. Fine-tune ResNet-50 with SGD (Nesterov momentum), a one-cycle learning rate schedule, label smoothing 0.1, and mixed precision. Random crop and horizontal flip are applied on the fly.
4. Run one epoch on 1 GPU and one on 2 GPUs (128 images per GPU in both) to measure speedup.
5. Train 18 epochs on 2 GPUs with DistributedDataParallel, then write `model.pth`, `classes.json` and `metrics.json`.

The reported accuracy is the last epoch's, not the best, so the score is not chosen by looking at the test set.

## Run locally

```
pip install -r requirements.txt torch torchvision
python app.py
```

This needs `model.pth`, `classes.json` and `metrics.json` in the same folder as `app.py`. Then open http://localhost:8000.
