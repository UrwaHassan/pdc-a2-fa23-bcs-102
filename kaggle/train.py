"""Kaggle training script for the Food-101 pipeline (FA23-BCS-102).

Runs as a Kaggle script kernel on GPU T4 x2.
  - First run  (no model.pt in the checkpoint dataset): ImageNet-pretrained ResNet-50,
    trained on all of train.txt.
  - Later runs (checkpoint dataset has model.pt): load it and train a few more epochs on
    the new batch rows plus a random sample of train.txt (replay, avoids forgetting).
Outputs in /kaggle/working: model.pt, metrics.json (+ timing.json and run_info.json).
"""
import os, sys, json, time, csv, random, subprocess
from pathlib import Path

# ----------------------------- settings -----------------------------
SMOKE = False                  # True = tiny quick test of the whole script (do NOT use its model)
STUDENT_ID = "FA23-BCS-102"
SEED = 1202834857              # from config/fa23-bcs-102.json
TRAIN_FRAC, TEST_FRAC = 0.70, 0.20
STORE, CROP = 256, 224         # images cached at 256 px, trained on random 224 px crops
FIRST_EPOCHS, RETRAIN_EPOCHS = 20, 5
FIRST_LR, RETRAIN_LR = 0.04, 0.01
REPLAY = 30000                 # random train.txt images mixed into every retrain
BS_PER_GPU = 128
MEASURE_SPEEDUP = True         # first run only: time one epoch on 1 GPU and on 2 GPUs

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
TMP = Path("/kaggle/temp")
try:
    TMP.mkdir(parents=True, exist_ok=True)
except Exception:
    TMP = Path("/tmp/cache")
    TMP.mkdir(parents=True, exist_ok=True)

# ----------------------------- worker (one copy per GPU) -----------------------------
WORKER = r'''
import os, time, json, argparse, threading, queue
import numpy as np, torch, torch.nn as nn, torch.distributed as dist
from torchvision import models
from torch.nn.parallel import DistributedDataParallel as DDP

ap = argparse.ArgumentParser()
ap.add_argument("--job", required=True)
ap.add_argument("--mode", default="train")
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--lr", type=float, default=0.04)
ap.add_argument("--init", default="")
a = ap.parse_args()
job = json.load(open(a.job))
STORE, CROP, BS = job["store"], job["crop"], job["bs"]

rank, local, world = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
torch.cuda.set_device(local)
dist.init_process_group("nccl")
torch.backends.cudnn.benchmark = True

Xtr, Ytr = np.load(job["xtr"], mmap_mode="r"), np.load(job["ytr"])
Xte, Yte = np.load(job["xte"], mmap_mode="r"), np.load(job["yte"])
MEAN = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1) * 255

def batches(epoch):
    idx = np.random.RandomState(epoch).permutation(len(Xtr))      # same shuffle on every GPU
    rng = np.random.RandomState(1000 * epoch + rank)
    per = BS * world
    for s in range(len(Xtr) // per):
        b = idx[s * per + rank * BS: s * per + (rank + 1) * BS]    # each GPU takes its own slice
        oy = rng.randint(0, STORE - CROP + 1, BS)
        ox = rng.randint(0, STORE - CROP + 1, BS)
        xb = np.stack([Xtr[i, y:y + CROP, x:x + CROP] for i, y, x in zip(b, oy, ox)])
        f = rng.rand(BS) < 0.5
        xb[f] = xb[f][:, :, ::-1]
        yield torch.from_numpy(np.ascontiguousarray(xb)), torch.from_numpy(Ytr[b])

def prefetch(gen, n=6):
    q = queue.Queue(n)
    def work():
        for item in gen:
            q.put(item)
        q.put(None)
    threading.Thread(target=work, daemon=True).start()
    while (item := q.get()) is not None:
        yield item

def prep(xb):
    x = xb.cuda(non_blocking=True).permute(0, 3, 1, 2).float()
    return ((x - MEAN) / STD).contiguous(memory_format=torch.channels_last)

crit = nn.CrossEntropyLoss(label_smoothing=0.1)

def run_epoch(ddp, opt, sched, scaler, epoch):
    ddp.train(); torch.cuda.synchronize(); dist.barrier(); t = time.time()
    tl = torch.zeros((), device="cuda"); c = torch.zeros((), device="cuda"); n = 0
    for xb, yb in prefetch(batches(epoch)):
        x, y = prep(xb), yb.cuda(non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            out = ddp(x)
        loss = crit(out.float(), y)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        if sched:
            sched.step()
        tl += loss.detach() * len(y); c += (out.argmax(1) == y).sum(); n += len(y)
    torch.cuda.synchronize(); dist.barrier()
    sec = time.time() - t
    dist.all_reduce(tl); dist.all_reduce(c)
    return tl.item() / (n * world), c.item() / (n * world), sec

@torch.no_grad()
def evaluate(model):
    model.eval()
    idx = np.arange(len(Xte))[rank::world]
    o = (STORE - CROP) // 2
    c = torch.zeros((), device="cuda")
    for s in range(0, len(idx), 256):
        b = idx[s:s + 256]
        xb = torch.from_numpy(np.ascontiguousarray(Xte[b][:, o:o + CROP, o:o + CROP]))
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(prep(xb))
        c += (out.argmax(1).cpu() == torch.from_numpy(Yte[b])).sum().item()
    dist.all_reduce(c)
    return c.item() / len(Xte)

if rank == 0 and not a.init:
    models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)   # download once
dist.barrier()
if a.init:
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 101)
    model.load_state_dict(torch.load(a.init, map_location="cpu"))
else:
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Linear(model.fc.in_features, 101)
model = model.cuda().to(memory_format=torch.channels_last)
ddp = DDP(model, device_ids=[local])
scaler = torch.amp.GradScaler("cuda")

if a.mode == "time":
    opt = torch.optim.SGD(ddp.parameters(), lr=0.01, momentum=0.9, nesterov=True, weight_decay=1e-4)
    _, _, sec = run_epoch(ddp, opt, None, scaler, 0)
    if rank == 0:
        print(f"{world} GPU(s): {sec:.1f}s per epoch", flush=True)
        json.dump({"gpus": world, "epoch_seconds": sec}, open(f'{job["tmp"]}/time_{world}gpu.json', "w"))
else:
    opt = torch.optim.SGD(ddp.parameters(), lr=a.lr, momentum=0.9, nesterov=True, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, epochs=a.epochs,
                steps_per_epoch=len(Xtr) // (BS * world), pct_start=0.15)
    t_start = time.time()
    for ep in range(1, a.epochs + 1):
        loss, tr_acc, sec = run_epoch(ddp, opt, sched, scaler, ep)
        te_acc = evaluate(model)
        if rank == 0:
            print(f"epoch {ep:2d}/{a.epochs}  loss {loss:.3f}  train_acc {tr_acc:.3f}  "
                  f"test_acc {te_acc:.4f}  ({sec:.0f}s)", flush=True)
    if rank == 0:
        torch.save(model.state_dict(), f'{job["out"]}/model.pt')
        json.dump({"accuracy": te_acc, "minutes": (time.time() - t_start) / 60},
                  open(f'{job["tmp"]}/result.json', "w"))
dist.barrier()
dist.destroy_process_group()
'''


# ----------------------------- helpers -----------------------------
def sh(cmd):
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait() != 0:
        raise RuntimeError("command failed: " + cmd)


def walk(pred):
    """Find files under /kaggle/input without walking into the 101k images."""
    out = []
    for root, dirs, files in os.walk(INPUT):
        if os.path.basename(root) == "images":
            dirs[:] = []
            continue
        for f in files:
            if pred(root, f):
                out.append(Path(root) / f)
    return out


def make_split(food):
    # Same logic as the instructor's split.py (same seed -> same split).
    meta = food / "meta"
    classes = [l.strip() for l in open(meta / "classes.txt") if l.strip()]
    per = {c: [] for c in classes}
    for name in ("train.txt", "test.txt"):
        for l in open(meta / name):
            if l.strip():
                per[l.strip().split("/")[0]].append(l.strip())
    train, test = [], []
    for ci, c in enumerate(sorted(classes)):
        ids = sorted(per[c])
        random.Random(SEED * 1000 + ci).shuffle(ids)
        a, b = round(len(ids) * TRAIN_FRAC), round(len(ids) * (TRAIN_FRAC + TEST_FRAC))
        train += ids[:a]
        test += ids[a:b]
    return sorted(classes), train, test


def main():
    T0 = time.time()
    import numpy as np
    import torch
    from PIL import Image
    from concurrent.futures import ThreadPoolExecutor
    from tqdm.auto import tqdm

    # ---- GPUs (the brief wants the GPU count in the log) ----
    n_gpu = torch.cuda.device_count()
    print(f"GPU count: {n_gpu}", flush=True)
    for i in range(n_gpu):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}", flush=True)
    if n_gpu < 2:
        raise SystemExit(f"ERROR: this job needs 2 GPUs (T4 x2) but only {n_gpu} visible. Check the accelerator setting.")
    WORLD = 2

    # ---- find inputs ----
    meta_files = walk(lambda r, f: f == "classes.txt" and os.path.basename(r) == "meta")
    if not meta_files:
        raise SystemExit("ERROR: Food-101 dataset not found under /kaggle/input")
    FOOD = meta_files[0].parent.parent
    IMG_DIR = FOOD / "images"
    print("Food-101 folder:", FOOD, flush=True)

    model_files = walk(lambda r, f: f == "model.pt")
    metric_files = walk(lambda r, f: f == "metrics.json")
    batch_files = sorted(walk(lambda r, f: f.startswith("batch") and f.endswith(".csv")))
    retrain = len(model_files) > 0
    print("MODE:", "RETRAIN" if retrain else "FIRST RUN", flush=True)

    classes, train_ids, test_ids = make_split(FOOD)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    if not SMOKE:
        assert len(classes) == 101 and len(train_ids) == 70700 and len(test_ids) == 20200, "split is wrong"
    print(f"classes={len(classes)} train.txt={len(train_ids)} test.txt={len(test_ids)}", flush=True)

    # ---- choose the training rows ----
    if not retrain:
        tr_ids = list(train_ids)
        batch_name = "none"
        epochs, lr, init = FIRST_EPOCHS, FIRST_LR, ""
    else:
        if not batch_files:
            raise SystemExit("ERROR: retrain needs a batch CSV in the batch dataset")
        if not metric_files:
            raise SystemExit("ERROR: checkpoint dataset has model.pt but no metrics.json")
        bf = batch_files[-1]
        batch_name = bf.stem
        rows, bad = [], 0
        with open(bf, newline="") as fh:
            for r in csv.DictReader(fh):
                iid = (r.get("image_id") or "").strip()
                lab = (r.get("label") or "").strip()
                if lab in class_to_idx and (IMG_DIR / f"{iid}.jpg").exists():
                    rows.append((iid, lab))
                else:
                    bad += 1
        print(f"batch {bf.name}: {len(rows)} usable rows, {bad} skipped", flush=True)
        n_replay = min(REPLAY if not SMOKE else 800, len(train_ids))
        replay = random.Random().sample(train_ids, n_replay)
        tr_ids = [i for i, _ in rows] + replay
        tr_labels_override = [class_to_idx[l] for _, l in rows] + [class_to_idx[i.split("/")[0]] for i in replay]
        epochs, lr, init = RETRAIN_EPOCHS, RETRAIN_LR, str(model_files[0])
        print(f"retrain set: {len(rows)} batch rows + {len(replay)} replay images", flush=True)
    if not retrain:
        tr_labels_override = [class_to_idx[i.split("/")[0]] for i in tr_ids]
    te_ids = list(test_ids)
    te_labels = [class_to_idx[i.split("/")[0]] for i in te_ids]

    if SMOKE:
        print("*** SMOKE TEST: tiny subset, 1 epoch. Do NOT use this model. ***", flush=True)
        keep = random.Random(0).sample(range(len(tr_ids)), min(1280, len(tr_ids)))
        tr_ids = [tr_ids[i] for i in keep]; tr_labels_override = [tr_labels_override[i] for i in keep]
        keep = random.Random(1).sample(range(len(te_ids)), 512)
        te_ids = [te_ids[i] for i in keep]; te_labels = [te_labels[i] for i in keep]
        epochs = 1

    # ---- cache images once as small raw pixels ----
    def build_cache(ids, labels, name):
        xp, yp = TMP / f"{name}_x.npy", TMP / f"{name}_y.npy"
        X = np.lib.format.open_memmap(xp, mode="w+", dtype=np.uint8, shape=(len(ids), STORE, STORE, 3))
        def load(i):
            im = Image.open(IMG_DIR / f"{ids[i]}.jpg")
            im.draft("RGB", (STORE, STORE))
            im = im.convert("RGB")
            w, h = im.size
            s = STORE / min(w, h)
            im = im.resize((max(STORE, round(w * s)), max(STORE, round(h * s))), Image.BILINEAR)
            w, h = im.size
            l, t = (w - STORE) // 2, (h - STORE) // 2
            X[i] = np.asarray(im.crop((l, t, l + STORE, t + STORE)))
        with ThreadPoolExecutor(32) as ex:
            list(tqdm(ex.map(load, range(len(ids))), total=len(ids), desc=name, mininterval=30))
        X.flush()
        del X
        np.save(yp, np.array(labels, dtype=np.int64))
        return str(xp), str(yp)

    t = time.time()
    xtr, ytr = build_cache(tr_ids, tr_labels_override, "train")
    xte, yte = build_cache(te_ids, te_labels, "test")
    print(f"image cache ready in {(time.time() - t) / 60:.1f} min", flush=True)

    job = {"xtr": xtr, "ytr": ytr, "xte": xte, "yte": yte, "store": STORE, "crop": CROP,
           "bs": BS_PER_GPU, "out": str(WORK), "tmp": str(TMP)}
    json.dump(job, open(TMP / "job.json", "w"))
    (TMP / "worker.py").write_text(WORKER)

    def run(nproc, extra):
        sh(f"{sys.executable} -m torch.distributed.run --standalone --nproc_per_node={nproc} "
           f"{TMP / 'worker.py'} --job {TMP / 'job.json'} {extra}")

    # ---- first run only: 1 GPU vs 2 GPU epoch time ----
    if not retrain and MEASURE_SPEEDUP and not SMOKE:
        run(1, "--mode time")
        run(2, "--mode time")
        t1 = json.load(open(TMP / "time_1gpu.json"))["epoch_seconds"]
        t2 = json.load(open(TMP / "time_2gpu.json"))["epoch_seconds"]
        timing = {"epoch_seconds_1gpu": t1, "epoch_seconds_2gpu": t2, "speedup": t1 / t2,
                  "batch_per_gpu": BS_PER_GPU, "train_resolution": CROP}
        json.dump(timing, open(WORK / "timing.json", "w"), indent=2)
        print(f"speedup = {t1 / t2:.2f}x", flush=True)

    # ---- train ----
    run(WORLD, f"--mode train --epochs {epochs} --lr {lr}" + (f" --init {init}" if init else ""))
    res = json.load(open(TMP / "result.json"))
    acc, minutes = round(res["accuracy"], 4), res["minutes"]

    # ---- metrics.json (exactly the fields /accuracy must return) ----
    if not retrain:
        metrics = {"accuracy": acc, "model_version": "build-1", "trained_on_batch": "none",
                   "gpus": WORLD, "train_minutes": round(minutes, 1), "student_id": STUDENT_ID}
    else:
        old = json.load(open(metric_files[0]))
        metrics = {"accuracy": acc, "model_version": "pending", "trained_on_batch": batch_name,
                   "gpus": old["gpus"], "train_minutes": old["train_minutes"], "student_id": STUDENT_ID}
    json.dump(metrics, open(WORK / "metrics.json", "w"), indent=2)
    json.dump({"mode": "retrain" if retrain else "first", "training_minutes": round(minutes, 2),
               "script_minutes": round((time.time() - T0) / 60, 2), "smoke": SMOKE,
               "finished_at": time.time()},
              open(WORK / "run_info.json", "w"), indent=2)
    print("METRICS:", json.dumps(metrics), flush=True)
    print(f"total script time: {(time.time() - T0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
