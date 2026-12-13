import io, json, os
import numpy as np
import torch, torch.nn as nn
from flask import Flask, request, jsonify, send_file
from PIL import Image, UnidentifiedImageError
from torchvision import models

BASE = os.path.dirname(os.path.abspath(__file__))
STORE, CROP = 256, 224   # must match training (kaggle/train.py)

# ---- load everything ONCE at startup ----
classes = json.load(open(os.path.join(BASE, "classes.json")))
metrics = json.load(open(os.path.join(BASE, "metrics.json")))

model = models.resnet50(weights=None)   # same shape as training, no download needed
model.fc = nn.Linear(model.fc.in_features, 101)
model.load_state_dict(torch.load(os.path.join(BASE, "model.pt"), map_location="cpu"))
model.eval()

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255


def preprocess(img):
    # identical to the test-time steps used during training
    img = img.convert("RGB")
    w, h = img.size
    s = STORE / min(w, h)
    img = img.resize((max(STORE, round(w * s)), max(STORE, round(h * s))), Image.BILINEAR)
    w, h = img.size
    l, t = (w - CROP) // 2, (h - CROP) // 2
    img = img.crop((l, t, l + CROP, t + CROP))
    x = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float().unsqueeze(0)
    return (x - MEAN) / STD


app = Flask(__name__)


@app.get("/")
def home():
    return send_file(os.path.join(BASE, "index.html"))


@app.get("/accuracy")
def accuracy():
    return jsonify(metrics)


@app.post("/predict")
def predict():
    f = request.files.get("image")
    if f is None:
        return jsonify({"error": "send the file in the form field 'image'"}), 400
    try:
        img = Image.open(io.BytesIO(f.read()))
        img.load()
    except (UnidentifiedImageError, OSError):
        return jsonify({"error": "not a valid image"}), 400
    with torch.no_grad():
        probs = torch.softmax(model(preprocess(img)), dim=1)[0]
    conf, idx = probs.max(0)
    return jsonify({"label": classes[idx.item()], "confidence": round(conf.item(), 4)})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
