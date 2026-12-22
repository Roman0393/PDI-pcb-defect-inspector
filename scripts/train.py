from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np, torch, yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
DATA = ROOT / "data" / "processed" / "copper"
RUNS, MET = ROOT / "runs", ROOT / "results" / "metrics"
NAMES = CFG["classes"]["copper"]
SEED = CFG["split"]["seed"]
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def save_metrics(name, payload):
    MET.mkdir(parents=True, exist_ok=True)
    (MET / f"{name}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def train_ultra(kind):
    p, aug = CFG["train"][kind], CFG["train"].get("aug", {})
    if kind == "yolo":
        from ultralytics import YOLO as M
    else:
        from ultralytics import RTDETR as M
    if not (DATA / "data.yaml").exists():
        raise SystemExit("Нет data/processed/copper/data.yaml — сначала prepare_data.py copper")
    t0, dev = time.time(), (0 if DEV == "cuda" else "cpu")
    M(p["weights"]).train(data=str(DATA / "data.yaml"), imgsz=p["imgsz"], epochs=p["epochs"],
                          batch=p["batch"], cache=p.get("cache", False), workers=p.get("workers", 2),
                          patience=p.get("patience", 30), device=dev, project=str(RUNS),
                          name=kind, exist_ok=True, seed=SEED, plots=True, **aug)
    best = RUNS / kind / "weights" / "best.pt"
    v = M(str(best)).val(data=str(DATA / "data.yaml"), split="test", imgsz=p["imgsz"],
                         device=dev, project=str(RUNS), name=f"{kind}_test", workers=0)
    save_metrics(kind, {"model": kind, "weights": best.relative_to(ROOT).as_posix(),
                        "imgsz": p["imgsz"], "epochs": p["epochs"], "device": DEV,
                        "mAP50": float(v.box.map50), "mAP50_95": float(v.box.map),
                        "precision": float(v.box.mp), "recall": float(v.box.mr),
                        "per_class_AP": dict(zip(NAMES, map(float, v.box.maps))),
                        "inference_ms": float(v.speed.get("inference", 0.0)),
                        "train_seconds": round(time.time() - t0, 1)})


class CopperDS(torch.utils.data.Dataset):
    """YOLO-разметка -> цели torchvision, letterbox с сохранением пропорций."""

    def __init__(self, split, imgsz):
        self.files = sorted(p for p in (DATA / "images" / split).iterdir()
                            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
        self.split, self.imgsz = split, imgsz

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        p = self.files[i]
        im0 = Image.open(p).convert("RGB")
        w0, h0 = im0.size
        s = self.imgsz / max(w0, h0)
        nw, nh = max(1, int(round(w0 * s))), max(1, int(round(h0 * s)))
        canvas = Image.new("RGB", (self.imgsz, self.imgsz), (114, 114, 114))
        canvas.paste(im0.resize((nw, nh)), (0, 0))
        t = torch.from_numpy(np.asarray(canvas, dtype=np.float32) / 255.0).permute(2, 0, 1)
        lp = DATA / "labels" / self.split / f"{p.stem}.txt"
        boxes, labels = [], []
        if lp.exists():
            for line in lp.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                c, cx, cy, bw, bh = map(float, line.split()[:5])
                x1, y1 = (cx - bw / 2) * w0 * s, (cy - bh / 2) * h0 * s
                x2, y2 = (cx + bw / 2) * w0 * s, (cy + bh / 2) * h0 * s
                if x2 - x1 > 2 and y2 - y1 > 2:
                    boxes.append([x1, y1, x2, y2]); labels.append(int(c) + 1)
        b = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        return t, {"boxes": b, "labels": torch.tensor(labels, dtype=torch.int64),
                   "image_id": torch.tensor([i]),
                   "area": (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]),
                   "iscrowd": torch.zeros(len(labels), dtype=torch.int64)}


def collate(batch):
    return tuple(zip(*batch))
def train_frcnn():
    from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchmetrics.detection import MeanAveragePrecision
    pf = CFG["train"]["frcnn"]
    imgsz, epochs, batch = pf["imgsz"], pf["epochs"], pf["batch"]
    dl = torch.utils.data.DataLoader(CopperDS("train", imgsz), batch_size=batch, shuffle=True,
                                     num_workers=2, collate_fn=collate)
    dv = torch.utils.data.DataLoader(CopperDS("val", imgsz), batch_size=1, shuffle=False,
                                     num_workers=0, collate_fn=collate)
    dt = torch.utils.data.DataLoader(CopperDS("test", imgsz), batch_size=1, shuffle=False,
                                     num_workers=0, collate_fn=collate)
    model = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT)
    inf = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(inf, len(NAMES) + 1)
    model.to(DEV)
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad],
                          lr=0.005, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=DEV == "cuda")
    wdir = RUNS / "frcnn" / "weights"; wdir.mkdir(parents=True, exist_ok=True)
    t0, best = time.time(), -1.0

    def evaluate(loader):
        model.eval()
        m = MeanAveragePrecision(box_format="xyxy", iou_type="bbox",
                                 backend="faster_coco_eval", class_metrics=True)
        with torch.no_grad():
            for imgs, tgts in loader:
                out = model([i.to(DEV) for i in imgs])
                m.update([{k: v.cpu() for k, v in o.items()} for o in out],
                         [{k: v.cpu() for k, v in t.items()} for t in tgts])
        r = m.compute()
        return float(r["map"]), float(r["map_50"]), r

    for ep in range(epochs):
        model.train()
        total = 0.0
        for imgs, tgts in dl:
            imgs = [i.to(DEV) for i in imgs]
            tgts = [{k: v.to(DEV) for k, v in t.items()} for t in tgts]
            with torch.amp.autocast("cuda", enabled=DEV == "cuda"):
                loss = sum(model(imgs, tgts).values())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            total += float(loss.item())
        sched.step()
        mp, m50, _ = evaluate(dv)
        print(f"epoch {ep+1}/{epochs} loss={total/max(len(dl),1):.3f} val mAP={mp:.4f} mAP50={m50:.4f}", flush=True)
        if mp > best:
            best = mp
            torch.save(model.state_dict(), wdir / "best.pt")

    model.load_state_dict(torch.load(wdir / "best.pt", map_location=DEV))
    mp, m50, r = evaluate(dt)
    pc = torch.atleast_1d(r["map_per_class"]).tolist()
    per_class = dict(zip(NAMES, map(float, pc))) if len(pc) == len(NAMES) else {}
    save_metrics("frcnn", {"model": "frcnn", "weights": (wdir / "best.pt").relative_to(ROOT).as_posix(),
                           "imgsz": imgsz, "epochs": epochs, "device": DEV,
                           "mAP50": m50, "mAP50_95": mp,
                           "per_class_AP": per_class,
                           "train_seconds": round(time.time() - t0, 1)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["yolo", "rtdetr", "frcnn"])
    a = ap.parse_args()
    RUNS.mkdir(exist_ok=True)
    torch.manual_seed(SEED); np.random.seed(SEED)
    print(f"Устройство: {DEV}", flush=True)
    train_frcnn() if a.model == "frcnn" else train_ultra(a.model)