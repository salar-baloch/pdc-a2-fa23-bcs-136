"""FA23-BCS-136 | Food-101 trainer for Kaggle (GPU T4 x2).
First run  : no model.pt in checkpoint dataset -> ImageNet ResNet-50, all of train.txt.
Later runs : load model.pt -> 5 epochs on new batch rows + 30,000 random train.txt images.
Benchmark  : BENCH=1 python train.py   (times 1 GPU vs 2 GPUs, then exits)
Never touches the reserved 10%. Never trains on test.txt."""
import os, sys, json, csv, time, random
from pathlib import Path
import torch, torch.nn as nn
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet50
from PIL import Image

STUDENT_ID = "FA23-BCS-136"
SEED, TR, TE = 150751004, 0.70, 0.20
FIRST_EPOCHS = int(os.environ.get("EPOCHS", 15))   # 15-20; raise/lower so train_minutes is 30-90
RETRAIN_EPOCHS, EXTRA_IMAGES = 5, 30000
BS_PER_GPU = 64
OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")

# ---------- identical split code to split.py (same seed -> same split) ----------
def split(seed, food_dir, tr=0.70, te=0.20):
    meta = Path(food_dir) / "meta"
    classes = [l.strip() for l in open(meta / "classes.txt") if l.strip()]
    per = {c: [] for c in classes}
    for name in ("train.txt", "test.txt"):
        for l in open(meta / name):
            if l.strip(): per[l.strip().split("/")[0]].append(l.strip())
    train, test, reserved = [], [], []
    for ci, c in enumerate(sorted(classes)):
        ids = sorted(per[c])
        random.Random(seed * 1000 + ci).shuffle(ids)
        a, b = round(len(ids) * tr), round(len(ids) * (tr + te))
        train += ids[:a]; test += ids[a:b]; reserved += ids[b:]
    return train, test, reserved

# ---------- locate things under /kaggle/input (depth-limited walk) ----------
def find(pred, root="/kaggle/input", depth=7):
    root = Path(root); base = len(root.parts)
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if x != "images"]
        if len(Path(d).parts) - base >= depth: dirs[:] = []
        hit = pred(Path(d), dirs, files)
        if hit: return hit
    return None

def find_food():
    return find(lambda d, dirs, f: d if (d / "meta" / "classes.txt").exists() else None)
def find_file(name):
    return find(lambda d, dirs, f: d / name if name in f else None)
def find_batch_csv():
    c = []
    find(lambda d, dirs, f: c.extend(d / x for x in f if x.lower().endswith(".csv")) and None)
    return sorted(c, key=lambda p: p.name)[-1] if c else None

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
TF_TRAIN = T.Compose([T.RandomResizedCrop(224, scale=(0.5, 1.0)), T.RandomHorizontalFlip(),
                      T.ToTensor(), T.Normalize(MEAN, STD)])
TF_EVAL = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize(MEAN, STD)])

class DS(Dataset):
    def __init__(s, items, cidx, root, tf): s.items, s.cidx, s.root, s.tf = items, cidx, root, tf
    def __len__(s): return len(s.items)
    def __getitem__(s, i):
        iid, lab = s.items[i]
        img = Image.open(f"{s.root}/images/{iid}.jpg").convert("RGB")
        return s.tf(img), s.cidx[lab]

def loader(items, cidx, root, train, bs):
    return DataLoader(DS(items, cidx, root, TF_TRAIN if train else TF_EVAL), batch_size=bs,
                      shuffle=train, drop_last=train, num_workers=4, pin_memory=True,
                      persistent_workers=True)

def build(n_classes=101, pretrained=True):
    m = resnet50(weights="IMAGENET1K_V2" if pretrained else None)
    m.fc = nn.Linear(2048, n_classes)
    return m

def train(model, dl, epochs, lr):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(dl), pct_start=0.15)
    scaler = torch.cuda.amp.GradScaler(); crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    for ep in range(epochs):
        model.train(); t0 = time.time(); tot = n = 0
        for x, y in dl:
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16): loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(y); n += len(y)
        print(f"epoch {ep+1}/{epochs} loss={tot/n:.4f} time={time.time()-t0:.0f}s", flush=True)

@torch.no_grad()
def evaluate(model, dl):
    model.eval(); ok = n = 0
    for x, y in dl:
        with torch.autocast("cuda", dtype=torch.float16): p = model(x.cuda(non_blocking=True)).argmax(1)
        ok += (p.cpu() == y).sum().item(); n += len(y)
    return ok / n

def benchmark(food, classes, cidx, train_ids):
    items = [(i, i.split("/")[0]) for i in random.Random(0).sample(train_ids, 8000)]
    res = {}
    for ids in ([0], [0, 1]):
        if max(ids) >= torch.cuda.device_count(): continue
        m = nn.DataParallel(build().cuda(), device_ids=ids)
        dl = loader(items, cidx, food, True, BS_PER_GPU * len(ids))
        opt = torch.optim.AdamW(m.parameters(), 1e-4); scaler = torch.cuda.amp.GradScaler()
        seen = 0; t0 = None
        for k, (x, y) in enumerate(dl):
            if k == 10: torch.cuda.synchronize(); t0 = time.time(); seen = 0
            with torch.autocast("cuda", dtype=torch.float16):
                loss = nn.functional.cross_entropy(m(x.cuda()), y.cuda())
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            seen += len(y)
        torch.cuda.synchronize(); ips = seen / (time.time() - t0)
        res[len(ids)] = 70700 / ips / 60
        print(f"{len(ids)} GPU(s): {ips:.0f} img/s -> est. full epoch {res[len(ids)]:.1f} min", flush=True)
    if 1 in res and 2 in res: print(f"SPEEDUP 2 GPU vs 1 GPU = {res[1]/res[2]:.2f}x")

def main():
    assert torch.cuda.is_available(), "enable GPU accelerator"
    ngpu = torch.cuda.device_count(); print("GPUs:", ngpu, flush=True)
    food = find_food(); assert food, "Food-101 dataset not attached"
    train_ids, test_ids, _ = split(SEED, food, TR, TE)       # reserved 10% is discarded
    print(f"food={food} train={len(train_ids)} test={len(test_ids)}")
    classes = sorted(l.strip() for l in open(food / "meta" / "classes.txt") if l.strip())
    cidx = {c: i for i, c in enumerate(classes)}
    if os.environ.get("BENCH"): return benchmark(food, classes, cidx, train_ids)

    ckpt = find_file("model.pt")
    train_items = [(i, i.split("/")[0]) for i in train_ids]
    test_items = [(i, i.split("/")[0]) for i in test_ids]
    t0 = time.time()
    if ckpt is None:
        print("MODE: first run (ImageNet-pretrained ResNet-50)")
        model = nn.DataParallel(build().cuda())
        train(model, loader(train_items, cidx, food, True, BS_PER_GPU * ngpu), FIRST_EPOCHS, 6e-4)
        batch_name, gpus, minutes_old = "none", ngpu, None
    else:
        print(f"MODE: retrain from {ckpt}")
        ck = torch.load(ckpt, map_location="cpu"); classes = ck["classes"]; cidx = {c: i for i, c in enumerate(classes)}
        net = build(pretrained=False); net.load_state_dict(ck["state_dict"])
        model = nn.DataParallel(net.cuda())
        csvp = find_batch_csv(); assert csvp, "no batch csv found"
        batch_name = csvp.stem; print("batch file:", csvp)
        rows = [(r["image_id"].strip(), r["label"].strip()) for r in csv.DictReader(open(csvp))]
        rows = [(i, l) for i, l in rows if l in cidx and os.path.exists(f"{food}/images/{i}.jpg")]
        extra = random.Random().sample(train_items, EXTRA_IMAGES)
        print(f"batch rows={len(rows)} extra={len(extra)}")
        train(model, loader(rows + extra, cidx, food, True, BS_PER_GPU * ngpu), RETRAIN_EPOCHS, 1e-4)
        old = {}
        mp = Path(ckpt).parent / "metrics.json"
        if mp.exists(): old = json.load(open(mp))
        gpus, minutes_old = old.get("gpus", ngpu), old.get("train_minutes")
    acc = evaluate(model, loader(test_items, cidx, food, False, 128))
    minutes = round((time.time() - t0) / 60, 1)
    print(f"TEST TOP-1 ACCURACY = {acc:.4f}  ({minutes} min)")
    torch.save({"state_dict": model.module.state_dict(), "classes": classes}, OUT / "model.pt")
    metrics = {"accuracy": round(acc, 4), "model_version": "build-0" if ckpt is None else "build-pending",
               "trained_on_batch": batch_name, "gpus": gpus,
               "train_minutes": minutes if minutes_old is None else minutes_old, "student_id": STUDENT_ID}
    json.dump(metrics, open(OUT / "metrics.json", "w")); print(metrics)

if __name__ == "__main__": main()