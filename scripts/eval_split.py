"""Оценка обученной модели на любом сплите: yolo / rtdetr / frcnn."""
from __future__ import annotations
import argparse, time
from pathlib import Path
import torch
from train import NAMES, DEV, ROOT, CopperDS

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="yolo", choices=["yolo", "rtdetr", "frcnn"])
ap.add_argument("--weights", default=None)
ap.add_argument("--split", default="test")
ap.add_argument("--imgsz", type=int, default=640)
a = ap.parse_args()

W = Path(a.weights) if a.weights else ROOT / "runs" / a.model / "weights" / "best.pt"

if a.model in ("yolo", "rtdetr"):
    from ultralytics import YOLO
    v = YOLO(str(W)).val(data=str(ROOT / "data/processed/copper/data.yaml"),
                         split=a.split, imgsz=a.imgsz, device=0, batch=8, workers=0)
    print(f"{a.model} [{a.split}]: mAP50={float(v.box.map50):.4f} "
          f"mAP50-95={float(v.box.map):.4f} P={float(v.box.mp):.4f} R={float(v.box.mr):.4f}")
else:
    from torchmetrics.detection import MeanAveragePrecision
    from torchvision.models.detection import fasterrcnn_resnet50_fpn
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    net = fasterrcnn_resnet50_fpn(weights=None)
    inf = net.roi_heads.box_predictor.cls_score.in_features
    net.roi_heads.box_predictor = FastRCNNPredictor(inf, len(NAMES) + 1)
    net.load_state_dict(torch.load(W, map_location=DEV))
    net.to(DEV).eval()
    dl = torch.utils.data.DataLoader(CopperDS(a.split, a.imgsz), batch_size=1, shuffle=False,
                                     num_workers=0, collate_fn=lambda b: tuple(zip(*b)))
    met = MeanAveragePrecision(box_format="xyxy", iou_type="bbox",
                               backend="faster_coco_eval", class_metrics=True)
    t0 = time.time()
    with torch.no_grad():
        for imgs, tgts in dl:
            out = net([i.to(DEV) for i in imgs])
            met.update([{k: v.cpu() for k, v in o.items()} for o in out],
                       [{k: v.cpu() for k, v in t.items()} for t in tgts])
    r = met.compute()
    print(f"frcnn [{a.split}]: mAP50={float(r['map_50']):.4f} mAP50-95={float(r['map']):.4f} "
          f"mar@100={float(r['mar_100']):.4f} {(time.time()-t0)*1000/max(len(dl),1):.1f} мс/кадр")