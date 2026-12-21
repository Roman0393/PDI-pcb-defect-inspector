from __future__ import annotations
import argparse, random
from pathlib import Path
import cv2, numpy as np, yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
NAMES = CFG["classes"]["copper"]
DATA = ROOT / "data" / "processed" / "copper"

ap = argparse.ArgumentParser(); ap.add_argument("--split", default="val"); a = ap.parse_args()
OUT = ROOT / "results" / f"inspect_{a.split}"; OUT.mkdir(parents=True, exist_ok=True)
files = sorted(p for p in (DATA / "images" / a.split).iterdir()
               if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
wh, nbox = [], []
for p in files:
    with Image.open(p) as im:
        W, H = im.size
    lp = DATA / "labels" / a.split / f"{p.stem}.txt"
    lines = [l for l in lp.read_text(encoding="utf-8").splitlines() if l.strip()] if lp.exists() else []
    nbox.append(len(lines))
    for l in lines:
        c, cx, cy, bw, bh = map(float, l.split()[:5])
        wh.append((bw * W, bh * H))
A = np.array(wh) if wh else np.zeros((1, 2))
print(f"{a.split}: кадров {len(files)}, боксов {len(wh)}, на кадр {np.mean(nbox):.2f}")
print(f"ширина med {np.median(A[:,0]):.1f}px, высота med {np.median(A[:,1]):.1f}px, "
      f"<16px {(A.min(axis=1)<16).mean()*100:.1f}%")
random.seed(3)
for p in random.sample(files, min(4, len(files))):
    with Image.open(p) as im:
        img = cv2.cvtColor(np.array(im.convert("RGB")), cv2.COLOR_RGB2BGR)
    H, W = img.shape[:2]
    lp = DATA / "labels" / a.split / f"{p.stem}.txt"
    zoom_done = False
    for l in [x for x in lp.read_text(encoding="utf-8").splitlines() if x.strip()]:
        c, cx, cy, bw, bh = map(float, l.split()[:5])
        x1, y1 = int((cx - bw / 2) * W), int((cy - bh / 2) * H)
        x2, y2 = int((cx + bw / 2) * W), int((cy + bh / 2) * H)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(img, NAMES[int(c)], (x1, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        if not zoom_done:
            r = 64
            zx1, zy1 = max(0, int(cx * W) - r), max(0, int(cy * H) - r)
            zx2, zy2 = min(W, int(cx * W) + r), min(H, int(cy * H) + r)
            crop = img[zy1:zy2, zx1:zx2]
            if crop.size:
                crop = cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
                ok, buf = cv2.imencode(".png", crop)
                if ok:
                    buf.tofile(str(OUT / f"zoom_{p.stem}.png"))
            zoom_done = True
    ok, buf = cv2.imencode(".jpg", img)
    if ok:
        buf.tofile(str(OUT / f"{p.stem}.jpg"))
print("сохранено в", OUT)