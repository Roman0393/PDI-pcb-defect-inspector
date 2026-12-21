"""Диагностика датасета: размеры кадров, размеры боксов, визуализация разметки."""
from __future__ import annotations
import random
from collections import Counter
from pathlib import Path
import cv2, numpy as np, yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
DATA = ROOT / "data" / "processed" / "copper"
OUT = ROOT / "results" / "dataset_check"; OUT.mkdir(parents=True, exist_ok=True)
NAMES = CFG["classes"]["copper"]


def main():
    files = sorted(p for p in (DATA / "images" / "train").iterdir()
                   if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    print("train изображений:", len(files))
    sizes, cls, wh, nbox = Counter(), Counter(), [], []
    for p in files:
        with Image.open(p) as im:
            W, H = im.size
        sizes[(W, H)] += 1
        lp = DATA / "labels" / "train" / f"{p.stem}.txt"
        lines = [l for l in lp.read_text(encoding="utf-8").splitlines() if l.strip()] if lp.exists() else []
        nbox.append(len(lines))
        for l in lines:
            c, cx, cy, bw, bh = map(float, l.split()[:5])
            cls[int(c)] += 1
            wh.append((bw * W, bh * H))
    print("размеры кадров (топ-5):", sizes.most_common(5))
    a = np.array(wh) if wh else np.zeros((1, 2))
    print(f"боксов {len(wh)}, на кадр в среднем {np.mean(nbox):.2f}")
    for nm, v in (("ширина", a[:, 0]), ("высота", a[:, 1])):
        print(f"{nm} px: min {v.min():.1f} / медиана {np.median(v):.1f} / max {v.max():.1f}")
    mn = a.min(axis=1)
    print(f"боксов с мин. стороной <8px: {(mn<8).mean()*100:.1f}% | <16px: {(mn<16).mean()*100:.1f}% | <32px: {(mn<32).mean()*100:.1f}%")
    print("классы:", {NAMES[k] if k < len(NAMES) else k: v for k, v in sorted(cls.items())})
    random.seed(42)
    for p in random.sample(files, min(6, len(files))):
        with Image.open(p) as im:
            img = cv2.cvtColor(np.array(im.convert("RGB")), cv2.COLOR_RGB2BGR)
        H, W = img.shape[:2]
        lp = DATA / "labels" / "train" / f"{p.stem}.txt"
        if lp.exists():
            for l in lp.read_text(encoding="utf-8").splitlines():
                if not l.strip():
                    continue
                c, cx, cy, bw, bh = map(float, l.split()[:5])
                x1, y1 = int((cx - bw / 2) * W), int((cy - bh / 2) * H)
                x2, y2 = int((cx + bw / 2) * W), int((cy + bh / 2) * H)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(img, NAMES[int(c)] if int(c) < len(NAMES) else str(int(c)),
                            (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        ok, buf = cv2.imencode(".jpg", img)
        if ok:
            buf.tofile(str(OUT / f"{p.stem}.jpg"))
    print("визуализация сохранена в:", OUT)


if __name__ == "__main__":
    main()