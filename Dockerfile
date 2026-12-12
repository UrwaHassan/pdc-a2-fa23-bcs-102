FROM python:3.11-slim

WORKDIR /app

# CPU-only PyTorch (much smaller than the GPU version; the VM has no GPU)
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# app + model + metrics + classes + page
COPY app.py index.html model.pth classes.json metrics.json ./

EXPOSE 8000
CMD ["gunicorn", "-b", "0.0.0.0:8000", "-w", "1", "--timeout", "120", "app:app"]
