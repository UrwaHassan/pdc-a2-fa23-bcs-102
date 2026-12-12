
import os, time, json, argparse, threading, queue
import numpy as np, torch, torch.nn as nn, torch.distributed as dist
from torchvision import models
from torch.nn.parallel import DistributedDataParallel as DDP

ap = argparse.ArgumentParser()
ap.add_argument("--mode", default="train")
ap.add_argument("--epochs", type=int, default=18)
a = ap.parse_args()

W, C = "/kaggle/working", "/kaggle/temp"
STORE, CROP, BS = 176, 160, 128          # BS = images per GPU
rank, local, world = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
torch.cuda.set_device(local)
dist.init_process_group("nccl")
torch.backends.cudnn.benchmark = True

Xtr, Ytr = np.load(f"{C}/train_x.npy", mmap_mode="r"), np.load(f"{C}/train_y.npy")
Xte, Yte = np.load(f"{C}/test_x.npy", mmap_mode="r"), np.load(f"{C}/test_y.npy")
MEAN = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1,3,1,1) * 255
STD  = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1,3,1,1) * 255

def batches(epoch):
    idx = np.random.RandomState(epoch).permutation(len(Xtr))      # same shuffle on every GPU
    rng = np.random.RandomState(1000 * epoch + rank)
    per = BS * world
    for s in range(len(Xtr) // per):
        b = idx[s*per + rank*BS : s*per + (rank+1)*BS]            # each GPU takes its own slice
        oy = rng.randint(0, STORE-CROP+1, BS); ox = rng.randint(0, STORE-CROP+1, BS)
        xb = np.stack([Xtr[i, y:y+CROP, x:x+CROP] for i, y, x in zip(b, oy, ox)])
        f = rng.rand(BS) < 0.5
        xb[f] = xb[f][:, :, ::-1]
        yield torch.from_numpy(np.ascontiguousarray(xb)), torch.from_numpy(Ytr[b])

def prefetch(gen, n=6):
    q = queue.Queue(n)
    def work():
        for item in gen: q.put(item)
        q.put(None)
    threading.Thread(target=work, daemon=True).start()
    while (item := q.get()) is not None: yield item

def prep(xb):
    x = xb.cuda(non_blocking=True).permute(0,3,1,2).float()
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
        if sched: sched.step()
        tl += loss.detach() * len(y); c += (out.argmax(1) == y).sum(); n += len(y)
    torch.cuda.synchronize(); dist.barrier()
    sec = time.time() - t
    dist.all_reduce(tl); dist.all_reduce(c)
    return tl.item() / (n * world), c.item() / (n * world), sec

@torch.no_grad()
def evaluate(model):
    model.eval()
    idx = np.arange(len(Xte))[rank::world]; o = (STORE - CROP) // 2
    c = torch.zeros((), device="cuda")
    for s in range(0, len(idx), 256):
        b = idx[s:s+256]
        xb = torch.from_numpy(np.ascontiguousarray(Xte[b][:, o:o+CROP, o:o+CROP]))
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(prep(xb))
        c += (out.argmax(1).cpu() == torch.from_numpy(Yte[b])).sum().item()
    dist.all_reduce(c)
    return c.item() / len(Xte)

if rank == 0: models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)   # download once
dist.barrier()
model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
model.fc = nn.Linear(model.fc.in_features, 101)
model = model.cuda().to(memory_format=torch.channels_last)
ddp = DDP(model, device_ids=[local])
scaler = torch.amp.GradScaler("cuda")

if a.mode == "time":
    opt = torch.optim.SGD(ddp.parameters(), lr=0.01, momentum=0.9, nesterov=True, weight_decay=1e-4)
    _, _, sec = run_epoch(ddp, opt, None, scaler, 0)
    if rank == 0:
        print(f"{world} GPU(s): {sec:.1f}s per epoch")
        json.dump({"gpus": world, "epoch_seconds": sec}, open(f"{W}/timing_{world}gpu.json", "w"))
else:
    opt = torch.optim.SGD(ddp.parameters(), lr=0.04, momentum=0.9, nesterov=True, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.04, epochs=a.epochs,
                steps_per_epoch=len(Xtr) // (BS * world), pct_start=0.15)
    t_start = time.time()
    for ep in range(1, a.epochs + 1):
        loss, tr_acc, sec = run_epoch(ddp, opt, sched, scaler, ep)
        te_acc = evaluate(model)
        if rank == 0:
            print(f"epoch {ep:2d}/{a.epochs}  loss {loss:.3f}  train_acc {tr_acc:.3f}  test_acc {te_acc:.4f}  ({sec:.0f}s)", flush=True)
            torch.save(model.state_dict(), f"{W}/model.pth")          # saved every epoch
    if rank == 0:
        classes = sorted(l.strip() for l in open("/kaggle/input/datasets/dansbecker/food-101/food-101/food-101/meta/classes.txt") if l.strip())
        json.dump(classes, open(f"{W}/classes.json", "w"))
        metrics = {"accuracy": round(te_acc, 4), "model_version": "build-1", "trained_on_batch": "none",
                   "gpus": world, "train_minutes": round((time.time() - t_start) / 60, 1), "student_id": "FA23-BCS-102"}
        json.dump(metrics, open(f"{W}/metrics.json", "w"), indent=2)
        print(metrics)
dist.destroy_process_group()
