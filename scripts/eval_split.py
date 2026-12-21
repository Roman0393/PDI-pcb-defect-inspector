import argparse
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--weights", default="runs/yolo/weights/best.pt")
ap.add_argument("--split", default="train")
a = ap.parse_args()
m = YOLO(str(ROOT / a.weights))
v = m.val(data=str(ROOT / "data/processed/copper/data.yaml"), split=a.split,
          imgsz=640, device=0, batch=8, workers=0)
print(f"{a.split}: mAP50={float(v.box.map50):.4f} mAP50-95={float(v.box.map):.4f} "
      f"P={float(v.box.mp):.4f} R={float(v.box.mr):.4f}")