from __future__ import annotations
import argparse, csv, json, random, re, shutil, traceback, zipfile
from collections import Counter, defaultdict
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2, numpy as np, requests, yaml
from PIL import Image
try:
    import pillow_heif; pillow_heif.register_heif_opener()
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
P = {k: ROOT / v for k, v in CFG["paths"].items()}
IMG_EXT = {".heic", ".jpg", ".jpeg", ".png", ".bmp"}
ROTS = [("0", None), ("90", cv2.ROTATE_90_CLOCKWISE),
        ("180", cv2.ROTATE_180), ("270", cv2.ROTATE_90_COUNTERCLOCKWISE)]


def gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def imwrite(path: Path, img) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix, img)
    if ok:
        buf.tofile(str(path))


def load_bgr(p: Path):
    with Image.open(p) as im:
        return cv2.cvtColor(np.array(im.convert("RGB")), cv2.COLOR_RGB2BGR)


def resize_long(img, long_side):
    h, w = img.shape[:2]
    s = long_side / max(h, w)
    return img if s >= 1 else cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


def board_bbox(img):
    """Сегментация платы по белому фону. Возвращает (bbox, доля фона)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    bg = ((hsv[:, :, 2] > 190) & (hsv[:, :, 1] < 60)).astype(np.uint8) * 255
    bg_frac = float((bg > 0).mean())
    fg = cv2.bitwise_not(bg)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None, bg_frac
    return cv2.boundingRect(max(cnts, key=cv2.contourArea)), bg_frac


def qc(crop, bbox, img_shape):
    g = gray(crop)
    small = cv2.resize(g, (800, max(1, int(800 * g.shape[0] / g.shape[1]))))
    x, y, w, h = bbox
    return {"sharpness": round(float(cv2.Laplacian(small, cv2.CV_64F).var()), 1),
            "coverage": round(w * h / (img_shape[0] * img_shape[1]), 3),
            "clipped": round(float((g > 250).mean()), 4)}


class Aligner:
    def __init__(self, ref):
        a = CFG["align"]
        self.a, self.ref = a, ref
        self.sift = cv2.SIFT_create(nfeatures=a["sift_features"])
        self.k2, self.d2 = self.sift.detectAndCompute(gray(ref), None)
        self.ref_g = gray(ref).astype(np.float32) / 255.0
        self.flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=64))
        self.shape = (ref.shape[1], ref.shape[0])

    def _sift(self, img, rot_name):
        if self.d2 is None:
            return None
        k1, d1 = self.sift.detectAndCompute(gray(img), None)
        if d1 is None or len(k1) < 8:
            return None
        good = []
        for pr in self.flann.knnMatch(d1, self.d2, k=2):
            if len(pr) == 2 and pr[0].distance < self.a["ratio"] * pr[1].distance:
                good.append(pr[0])
        if len(good) < self.a["min_inliers"]:
            return None
        src = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([self.k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, self.a["ransac_thresh"])
        if H is None or mask is None:
            return None
        keep = mask.ravel() == 1
        if keep.sum() < self.a["min_inliers"] or not (0.2 < float(np.linalg.det(H[:2, :2])) < 5.0):
            return None
        proj = cv2.perspectiveTransform(src, H).reshape(-1, 2)
        res = float(np.median(np.linalg.norm(proj[keep] - dst.reshape(-1, 2)[keep], axis=1)))
        white = np.full(img.shape[:2], 255, np.uint8)
        return {"method": "sift", "rotation": rot_name, "H": H.tolist(),
                "inliers": int(keep.sum()), "residual_px": round(res, 2), "ecc_cc": None,
                "warped": cv2.warpPerspective(img, H, self.shape),
                "valid": cv2.warpPerspective(white, H, self.shape)}

    def _ecc(self, img, rot_name):
        w, h = self.shape
        t = cv2.resize(img, (w, h))
        g2 = gray(t).astype(np.float32) / 255.0
        warp = np.eye(2, 3, dtype=np.float32)
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-6)
        try:
            cc, warp = cv2.findTransformECC(self.ref_g, g2, warp, cv2.MOTION_AFFINE, crit, None, 5)
        except cv2.error:
            return None
        if cc < self.a["ecc_min_cc"]:
            return None
        fl = cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP
        return {"method": "ecc", "rotation": rot_name, "H": None, "inliers": None,
                "residual_px": None, "ecc_cc": round(float(cc), 4),
                "warped": cv2.warpAffine(t, warp, (w, h), flags=fl),
                "valid": cv2.warpAffine(np.full(t.shape[:2], 255, np.uint8), warp, (w, h), flags=fl)}

    def align(self, img):
        r = self._sift(img, "0")
        if r:
            return r
        variants = ROTS[1:] if self.a.get("try_rotations", True) else []
        for name, code in variants:
            r = self._sift(cv2.rotate(img, code), name)
            if r:
                return r
        if self.a.get("ecc_fallback", True):
            for name, code in ([("0", None)] + variants):
                r = self._ecc(img if code is None else cv2.rotate(img, code), name)
                if r:
                    return r
        if self.a.get("bbox_last_resort", True):
            return {"method": "bbox", "rotation": "0", "H": None, "inliers": None,
                    "residual_px": None, "ecc_cc": None,
                    "warped": cv2.resize(img, self.shape),
                    "valid": np.full((self.shape[1], self.shape[0]), 255, np.uint8)}
        return None


def mask_raster(shape, polys, margin):
    h, w = shape[:2]
    m = np.zeros((h, w), np.uint8)
    for poly in polys:
        cv2.fillPoly(m, [np.array([[int(px * w), int(py * h)] for px, py in poly], np.int32)], 255)
    b = int(margin * min(h, w))
    if b > 0:
        m[:b, :] = 255; m[-b:, :] = 255; m[:, :b] = 255; m[:, -b:] = 255
    return cv2.dilate(m, np.ones((9, 9), np.uint8))


def _flat(g, sigma):
    b = cv2.GaussianBlur(g, (0, 0), sigma).astype(np.float32) + 1.0
    return np.clip(g.astype(np.float32) / b * 128.0, 0, 255).astype(np.uint8)


def _board_region(img):
    g = cv2.GaussianBlur(gray(img), (5, 5), 0)
    _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    if cnts:
        cv2.drawContours(out, [max(cnts, key=cv2.contourArea)], -1, 255, -1)
    return cv2.erode(out, np.ones((7, 7), np.uint8))


def find_candidates(ref, test, ignore, valid):
    c = CFG["candidates"]
    if test.shape[:2] != ref.shape[:2]:
        test = cv2.resize(test, (ref.shape[1], ref.shape[0]))
    g1, g2 = _flat(gray(ref), c["flat_sigma"]), _flat(gray(test), c["flat_sigma"])
    k = np.ones((c["tol_kernel"],) * 2, np.uint8)
    lo, hi = cv2.erode(g1, k).astype(np.int16), cv2.dilate(g1, k).astype(np.int16)
    gi = g2.astype(np.int16)
    d = np.maximum(np.maximum(gi - hi, lo - gi), 0).astype(np.uint8)
    d = cv2.GaussianBlur(d, (5, 5), 0)
    inside = ((ignore == 0) & (valid >= 250)
              & (_board_region(ref) > 0) & (_board_region(test) > 0))
    if c.get("mask_highlights", True):
        hl = np.zeros(inside.shape, np.uint8)
        for im in (ref, test):
            hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
            hl |= ((hsv[:, :, 2] > 245) & (hsv[:, :, 1] < 40)).astype(np.uint8) * 255
        inside &= (cv2.dilate(hl, np.ones((5, 5), np.uint8)) == 0)
    vals = d[inside]
    if vals.size < 500:
        return [], 0.0
    otsu, _ = cv2.threshold(vals.reshape(1, -1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = float(np.clip(otsu, c["diff_thresh"], c["thr_cap"]))
    _, th = cv2.threshold(d, thr, 255, cv2.THRESH_BINARY)
    th[~inside] = 0
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((c["morph_kernel"],) * 2, np.uint8))
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((c["close_kernel"],) * 2, np.uint8))
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = th.shape
    amin = max(c["min_area_px"], int(c["min_area_frac"] * h * w))
    out = []
    for cn in cnts:
        x, y, bw, bh = cv2.boundingRect(cn)
        area = bw * bh
        if area < amin or area > c["max_area_frac"] * h * w:
            continue
        fill = float(cv2.countNonZero(th[y:y + bh, x:x + bw])) / area
        mean = float(d[y:y + bh, x:x + bw].mean())
        if fill < c["min_fill"] or mean < thr * 0.6:
            continue
        out.append({"bbox_norm": [round(x / w, 5), round(y / h, 5),
                                  round((x + bw) / w, 5), round((y + bh) / h, 5)],
                    "area_px": int(area), "fill": round(fill, 3),
                    "score": round(mean / 255, 3), "rank": round(mean * (area ** 0.5), 1)})
    out.sort(key=lambda r: -r["rank"])
    return out[:c["max_candidates"]], round(thr, 1)


def cmd_sessions(boards_filter):
    ws, zc = CFG["qc"]["work_size"], CFG["qc"]["zone_coverage"]
    masks = json.loads(P["masks"].read_text(encoding="utf-8")) if P["masks"].exists() else {}
    cdir = ROOT / "results" / "candidates"; cdir.mkdir(parents=True, exist_ok=True)
    manifest, rows, splits, problems = {}, [], {}, []
    try:
        for tdir in sorted(p for p in P["sessions"].iterdir() if p.is_dir()):
            t = tdir.name
            if boards_filter and t not in boards_filter:
                continue
            canon, frames = {}, {}
            for state in ("good", "defect"):
                d = tdir / state
                if not d.exists():
                    continue
                recs = []
                for f in sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXT):
                    try:
                        img = resize_long(load_bgr(f), ws)
                    except Exception as e:
                        print(f"[WARN] не читается {f.name}: {e}"); continue
                    bb, bgf = board_bbox(img)
                    if bb is None:
                        continue
                    x, y, w, h = bb
                    crop = img[y:y + h, x:x + w]
                    m = qc(crop, bb, img.shape)
                    m["bg_frac"] = round(bgf, 3)
                    ok = (m["sharpness"] >= CFG["qc"]["min_sharpness"]
                          and m["coverage"] >= CFG["qc"]["min_coverage"]
                          and m["clipped"] <= CFG["qc"]["max_clipped"])
                    recs.append({"file": f.name, "qc": m, "ok": ok, "crop": crop})
                if not recs:
                    continue
                med_cov = float(np.median([r["qc"]["coverage"] for r in recs]))
                med_bg = float(np.median([r["qc"]["bg_frac"] for r in recs]))
                for r in recs:
                    c, b = r["qc"]["coverage"], r["qc"]["bg_frac"]
                    r["view"] = "zone" if (c >= 0.95 or c > 1.4 * med_cov or b < 0.5 * med_bg) else "overview"
                    rows.append({"board": t, "state": state, "file": r["file"],
                                 "view": r["view"], **r["qc"], "ok": r["ok"]})
                ov = [r for r in recs if r["view"] == "overview"]
                if not ov:
                    ov = recs
                bgs = sorted(r["qc"]["bg_frac"] for r in recs)
                cvs = sorted(r["qc"]["coverage"] for r in recs)
                print(f"[{t}/{state}] фон {bgs[0]}/{bgs[len(bgs)//2]}/{bgs[-1]}, "
                      f"покрытие {cvs[0]}/{cvs[len(cvs)//2]}/{cvs[-1]} | "
                      f"обзор {len(ov)}, зона {len(recs)-len(ov)}", flush=True)
                if len(ov) < 5:
                    print(f"[{t}/{state}] ВНИМАНИЕ: обзорных кадров мало — сессия снята крупным планом", flush=True)
                print(f"[{t}/{state}] загружено {len(recs)}, совмещаю...", flush=True)
                pool = [r for r in ov if r["ok"]] or ov
                best = max(pool, key=lambda r: r["qc"]["sharpness"])
                canon[state] = best
                outdir = P["processed"] / t / state
                imwrite(outdir / f"{t}_{state}_canonical.png", best["crop"])
                al_obj, entries, methods = Aligner(best["crop"]), [], Counter()
                for r in recs:
                    if r["view"] == "zone":
                        name = f"{t}_{state}_zone_{Path(r['file']).stem}.png"
                        imwrite(outdir / name, r["crop"])
                        entries.append({"file": r["file"], "view": "zone", "ok": r["ok"], "qc": r["qc"],
                                        "processed": (outdir / name).relative_to(ROOT).as_posix(),
                                        "canonical": False, "align": None})
                        methods["zone"] += 1
                        continue
                    al = al_obj.align(r["crop"])
                    methods[al["method"] if al else "fail"] += 1
                    name = f"{t}_{state}_{Path(r['file']).stem}.png"
                    imwrite(outdir / name, al["warped"] if al else r["crop"])
                    entries.append({"file": r["file"], "view": "overview", "ok": r["ok"], "qc": r["qc"],
                                    "processed": (outdir / name).relative_to(ROOT).as_posix(),
                                    "canonical": r is best,
                                    "align": None if al is None else
                                    {k: al.get(k) for k in ("method", "rotation", "H", "inliers",
                                                            "residual_px", "ecc_cc")}})
                frames[state] = entries
                sh = sorted(r["qc"]["sharpness"] for r in ov)
                print(f"[{t}/{state}] всего {len(recs)} (обзор {len(ov)}, зона {len(recs)-len(ov)}), "
                      f"годных {sum(r['ok'] for r in recs)}, резкость {sh[0]}/{sh[len(sh)//2]}/{sh[-1]}, "
                      f"методы {dict(methods)}, канон: {best['file']}")
            h_d2g, info = None, {}
            if "good" in canon and "defect" in canon:
                try:
                    ref = canon["good"]["crop"]
                    al = Aligner(ref).align(canon["defect"]["crop"])
                    if al is None:
                        problems.append(t)
                        print(f"[{t}] ВНИМАНИЕ: брак не совмещается с эталоном")
                    else:
                        test, valid = al["warped"], al["valid"]
                        h_d2g = al.get("H")
                        info = {k: al.get(k) for k in ("method", "rotation", "inliers", "residual_px", "ecc_cc")}
                        ign = mask_raster(test.shape, masks.get(t, []), CFG["candidates"]["border_margin"])
                        cand, thr = find_candidates(ref, test, ign, valid)
                        (cdir / f"{t}.json").write_text(json.dumps(
                            {"board": t, "align": info, "threshold": thr, "candidates": cand},
                            ensure_ascii=False, indent=2), encoding="utf-8")
                        prev = test.copy(); hh, ww = prev.shape[:2]
                        for i, cd in enumerate(cand, 1):
                            x1, y1, x2, y2 = cd["bbox_norm"]
                            p1, p2 = (int(x1 * ww), int(y1 * hh)), (int(x2 * ww), int(y2 * hh))
                            cv2.rectangle(prev, p1, p2, (0, 0, 255), 2)
                            cv2.putText(prev, str(i), (p1[0], max(15, p1[1] - 5)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                        imwrite(cdir / f"{t}_preview.jpg", prev)
                        warn = " (НИЗКАЯ НАДЁЖНОСТЬ)" if al["method"] == "bbox" else ""
                        print(f"[{t}] совмещение {info} | порог {thr} | кандидатов {len(cand)}{warn}")
                except Exception:
                    problems.append(t)
                    print(f"[{t}] ОШИБКА:\n{traceback.format_exc()}")
            manifest[t] = {"canonical": {k: v["file"] for k, v in canon.items()},
                           "H_defect_to_good": h_d2g, "align_defect_to_good": info, "frames": frames}
            good = [e["file"] for e in frames.get("good", []) if e["ok"] and e["view"] == "overview"]
            random.Random(CFG["split"]["seed"]).shuffle(good)
            k = int(len(good) * CFG["split"]["good_train_frac"])
            splits[t] = {"train": good[:k], "val": good[k:],
                         "test": [e["file"] for e in frames.get("defect", []) if e["view"] == "overview"]}
    finally:
        (P["processed"] / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                                      encoding="utf-8")
        old = json.loads(P["splits"].read_text(encoding="utf-8")) if P["splits"].exists() else {}
        old.setdefault("sessions", {}).update(splits)
        P["splits"].write_text(json.dumps(old, ensure_ascii=False, indent=2), encoding="utf-8")
        if rows:
            with (ROOT / "results" / "qc_report.csv").open("w", newline="", encoding="utf-8") as f:
                wr = csv.DictWriter(f, fieldnames=["board", "state", "file", "view",
                                                   "sharpness", "coverage", "clipped", "bg_frac", "ok"])
                wr.writeheader(); wr.writerows(rows)
        print(f"QC: кадров {len(rows)}, отбраковано {sum(not r['ok'] for r in rows)}")
        if problems:
            print("Требуют внимания:", ", ".join(problems))


def _extract(z, raw):
    dst = raw / z.stem
    if not dst.exists():
        with zipfile.ZipFile(z) as f:
            f.extractall(dst)
    inner = [p for p in dst.iterdir() if p.is_dir()]
    return inner[0] if len(inner) == 1 else dst


def _norm(s):
    return s.strip().lower().replace(" ", "_").replace("-", "_")


def _boxes(ann, names):
    nn = [_norm(x) for x in names]
    if ann.suffix.lower() == ".xml":
        for ob in ET.parse(ann).getroot().iter("object"):
            nm = _norm(ob.findtext("name", ""))
            cls = nn.index(nm) if nm in nn else 0
            b = ob.find("bndbox")
            yield cls, *(float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
    else:
        for line in ann.read_text(encoding="utf-8", errors="replace").splitlines():
            t = [v for v in re.split(r"[,\s]+", line.strip()) if v]
            if len(t) >= 5:
                x1, y1, x2, y2, c = map(float, t[:5])
                yield int(c), x1, y1, x2, y2


def cmd_copper(src, inspect_only):
    names = CFG["classes"]["copper"]
    raw = P["raw"]; raw.mkdir(parents=True, exist_ok=True)
    if not src:
        raise SystemExit(
            "Нужен локальный архив датасета дефектов меди.\n"
            " Roboflow Universe: 'PCB Defects Detection' -> Download -> YOLOv8 -> zip\n"
            " или Kaggle: akhatova/pcb-defects -> Download\n"
            "Затем: python scripts/prepare_data.py copper --src C:\\projects\\pku.zip")
    base = Path(src)
    if base.suffix.lower() == ".zip":
        base = _extract(base, raw)

    out = P["processed"] / "copper"
    groups_of, records = {}, []

    yamls = list(base.rglob("data.yaml"))
    if yamls:
        root = yamls[0].parent
        labs = {p.stem: p for p in root.rglob("*.txt") if p.parent.name == "labels"}
        imgs = [p for p in root.rglob("*") if p.suffix.lower() in IMG_EXT]
        print(f"Формат: готовый YOLO | картинок {len(imgs)}, меток {len(labs)}")
        for ip in imgs:
            lp = labs.get(ip.stem)
            if lp is None:
                continue
            lines = [l for l in lp.read_text(encoding="utf-8").splitlines() if l.strip()]
            records.append((ip.stem, ip, None, lines))
    else:
        imgs = {p.stem: p for p in base.rglob("*")
                if p.suffix.lower() in IMG_EXT and "template" not in p.stem.lower()}
        anns = {p.stem: p for p in base.rglob("*") if p.suffix.lower() in {".txt", ".xml"}}
        print(f"Формат: разметка XML/TXT | картинок {len(imgs)}, разметок {len(anns)}")
        if anns:
            s = next(iter(anns.values()))
            print("Пример:", s.name, "\n", s.read_text(encoding="utf-8", errors="replace")[:300])
        for stem, ip in imgs.items():
            if stem not in anns:
                continue
            with Image.open(ip) as im:
                w, h = im.size
            bx = list(_boxes(anns[stem], names))
            if not bx:
                continue
            lines = [f"{c} {(x1+x2)/2/w:.6f} {(y1+y2)/2/h:.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}"
                     for c, x1, y1, x2, y2 in bx]
            records.append((stem, ip, (w, h), lines))

    if inspect_only:
        return
    if not records:
        raise SystemExit("Пары не распознаны — пришли вывод выше, добавлю парсер.")
    records.sort(key=lambda r: r[0])
    if CFG["split"].get("dedup_by_base", True):
        seen, uniq = set(), []
        for rec in records:
            base = re.split(r"_jpg", rec[0])[0]
            if base in seen:
                continue
            seen.add(base); uniq.append(rec)
        print(f"Дедупликация: {len(records)} -> {len(uniq)} кадров (по базовому имени)")
        records = uniq

    # основная группировка: базовое имя = уникальное изображение
    for stem, *_ in records:
        groups_of[stem] = re.split(r"_jpg", stem)[0]
    tmpl_of = {stem: re.split(r"[_\-.]", stem)[0] for stem, *_ in records}
    groups = sorted(set(groups_of.values()))
    random.Random(CFG["split"]["seed"]).shuffle(groups)
    r = CFG["split"]["deeppcb_ratios"]; n = len(groups)
    parts = {"train": groups[:int(r[0] * n)],
             "val": groups[int(r[0] * n):int((r[0] + r[1]) * n)],
             "test": groups[int((r[0] + r[1]) * n):]}
    assert not (set(parts["train"]) & set(parts["test"])) and not (set(parts["val"]) & set(parts["test"]))
    where = {g: k for k, gs in parts.items() for g in gs}

    # дополнительная строгая разбивка по шаблонам плат (для эксперимента об обобщении)
    tg = sorted(set(tmpl_of.values()))
    random.Random(CFG["split"]["seed"] + 1).shuffle(tg)
    m = len(tg)
    tparts = {"train": tg[:int(r[0] * m)],
              "val": tg[int(r[0] * m):int((r[0] + r[1]) * m)],
              "test": tg[int((r[0] + r[1]) * m):]}

    hist = defaultdict(Counter)
    for stem, ip, _, lines in records:
        sp = where[groups_of[stem]]
        (out / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out / "labels" / sp).mkdir(parents=True, exist_ok=True)
        shutil.copy(ip, out / "images" / sp / f"{stem}{ip.suffix}")
        (out / "labels" / sp / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")
        for l in lines:
            c = int(float(l.split()[0]))
            hist[sp][names[c] if c < len(names) else str(c)] += 1

    (out / "data.yaml").write_text(
        f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n"
        + "".join(f"  {i}: {nm}\n" for i, nm in enumerate(names)), encoding="utf-8")
    old = json.loads(P["splits"].read_text(encoding="utf-8")) if P["splits"].exists() else {}
    old["copper"] = parts
    old["copper_by_template"] = tparts
    P["splits"].write_text(json.dumps(old, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Датасет меди: изображений {len(records)}, уникальных кадров {n} -> "
          + ", ".join(f"{k} {len(v)}" for k, v in parts.items()))
    print(f"Шаблонов плат {m} -> строгий сплит: " + ", ".join(f"{k} {len(v)}" for k, v in tparts.items()))
    for sp in parts:
        print(sp, dict(hist[sp]))
    print("Сплит по изображениям, производные не пересекаются: OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sessions", "copper"])
    ap.add_argument("--boards"); ap.add_argument("--src"); ap.add_argument("--inspect-only", action="store_true")
    a = ap.parse_args()
    (ROOT / "results").mkdir(exist_ok=True)
    if a.cmd == "sessions":
        cmd_sessions(set(a.boards.split(",")) if a.boards else None)
    else:
        cmd_copper(a.src, a.inspect_only)