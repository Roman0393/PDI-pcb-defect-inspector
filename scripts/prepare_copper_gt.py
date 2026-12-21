from __future__ import annotations
import argparse, json, random, shutil
from collections import Counter, defaultdict
from pathlib import Path
import cv2, numpy as np, yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
NAMES = CFG["classes"]["copper"]
TILE, JITTER, VARIANTS = 256, 48, 3
WORK, THR, MIN_AREA, MARGIN = 1600, 30, 30, 0.5
SEED = CFG["split"]["seed"]
ORDER = sorted(NAMES, key=len, reverse=True)

sift = cv2.SIFT_create(nfeatures=6000)
bf = cv2.BFMatcher()


def load(p):
    return cv2.cvtColor(np.array(Image.open(p).convert("RGB")), cv2.COLOR_RGB2BGR)


def small(im):
    s = WORK / max(im.shape[:2])
    return (cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else im), s


def defects(tpl, dfc):
    t, _ = small(tpl); d, s = small(dfc)
    k1, d1 = sift.detectAndCompute(cv2.cvtColor(t, cv2.COLOR_BGR2GRAY), None)
    k2, d2 = sift.detectAndCompute(cv2.cvtColor(d, cv2.COLOR_BGR2GRAY), None)
    if d1 is None or d2 is None:
        return None
    good = [p for p, q in bf.knnMatch(d1, d2, k=2) if p.distance < 0.8 * q.distance]
    if len(good) < 20:
        return None
    src = np.float32([k1[g.queryIdx].pt for g in good]).reshape(-1, 1, 2)
    dst = np.float32([k2[g.trainIdx].pt for g in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    if H is None:
        return None
    h, w = d.shape[:2]
    warped = cv2.warpPerspective(t, H, (w, h))
    valid = cv2.warpPerspective(np.full(t.shape[:2], 255, np.uint8), H, (w, h))
    g1 = cv2.GaussianBlur(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    g2 = cv2.GaussianBlur(cv2.cvtColor(d, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    _, m = cv2.threshold(cv2.absdiff(g1, g2), THR, 255, cv2.THRESH_BINARY)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    m[valid < 250] = 0
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        if bw * bh < MIN_AREA:
            continue
        x1, y1, x2, y2 = x / s, y / s, (x + bw) / s, (y + bh) / s
        mw, mh = (x2 - x1) * MARGIN / 2, (y2 - y1) * MARGIN / 2
        out.append([max(0, x1 - mw), max(0, y1 - mh),
                    min(dfc.shape[1], x2 + mw), min(dfc.shape[0], y2 + mh)])
    return out


def make_tile(img, boxes, anchor, rng, jitter, flip):
    H, W = img.shape[:2]
    ax1, ay1, ax2, ay2 = anchor
    if ax2 - ax1 >= TILE or ay2 - ay1 >= TILE or W < TILE or H < TILE:
        return None
    cx, cy = (ax1 + ax2) / 2, (ay1 + ay2) / 2
    dx = rng.uniform(-jitter, jitter) if jitter else 0.0
    dy = rng.uniform(-jitter, jitter) if jitter else 0.0
    lo_x, hi_x = max(0.0, ax2 - TILE), min(ax1, W - TILE)
    lo_y, hi_y = max(0.0, ay2 - TILE), min(ay1, H - TILE)
    if hi_x < lo_x or hi_y < lo_y:
        return None
    x1 = int(round(float(np.clip(cx + dx - TILE / 2, lo_x, hi_x))))
    y1 = int(round(float(np.clip(cy + dy - TILE / 2, lo_y, hi_y))))
    t = img[y1:y1 + TILE, x1:x1 + TILE].copy()
    lines = []
    for c, bx1, by1, bx2, by2 in boxes:
        if bx1 < x1 or by1 < y1 or bx2 > x1 + TILE or by2 > y1 + TILE:
            continue
        nx1, ny1, nx2, ny2 = bx1 - x1, by1 - y1, bx2 - x1, by2 - y1
        if flip in (1, 3):
            nx1, nx2 = TILE - nx2, TILE - nx1
        if flip in (2, 3):
            ny1, ny2 = TILE - ny2, TILE - ny1
        lines.append(f"{c} {(nx1+nx2)/2/TILE:.6f} {(ny1+ny2)/2/TILE:.6f} "
                     f"{(nx2-nx1)/TILE:.6f} {(ny2-ny1)/TILE:.6f}")
    if not lines:
        return None
    if flip in (1, 3):
        t = cv2.flip(t, 1)
    if flip in (2, 3):
        t = cv2.flip(t, 0)
    return t, lines


def main(src):
    base = Path(src)
    imgs = {p.stem: p for p in base.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}}
    xmls = {p.stem for p in base.rglob("*.xml")}
    tpl = {s: imgs[s] for s in imgs if s not in xmls}
    srcs = sorted(s for s in imgs if s in xmls)
    print(f"дефектных кадров {len(srcs)}, эталонов {len(tpl)}")
    rng = random.Random(SEED); sh = srcs[:]; rng.shuffle(sh)
    r = CFG["split"]["deeppcb_ratios"]; n = len(sh)
    parts = {"train": sh[:int(r[0]*n)], "val": sh[int(r[0]*n):int((r[0]+r[1])*n)],
             "test": sh[int((r[0]+r[1])*n):]}
    where = {s: k for k, ss in parts.items() for s in ss}
    out = ROOT / "data" / "processed" / "copper"
    if out.exists():
        shutil.rmtree(out)
    hist, cnt, skipped, ndef = defaultdict(Counter), Counter(), 0, 0
    for stem in srcs:
        cls = next((NAMES.index(x) for x in ORDER if x in stem), None)
        cand = [s for s in tpl if s.split("_")[0] == stem.split("_")[0]]
        if cls is None or not cand:
            skipped += 1; continue
        dfc = load(imgs[stem])
        bb = defects(load(tpl[cand[0]]), dfc)
        if not bb or len(bb) > 20:
            skipped += 1; continue
        ndef += len(bb)
        boxes = [(cls, *b) for b in bb]
        sp = where[stem]
        local = random.Random(sum(map(ord, stem)))
        for bi, anchor in enumerate(bb):
            for v in range(VARIANTS if sp == "train" else 1):
                made = make_tile(dfc, boxes, anchor, local,
                                 JITTER if sp == "train" else 0.0,
                                 local.choice([0, 1, 2, 3]) if sp == "train" else 0)
                if made is None:
                    continue
                tile, lines = made
                name = f"{stem}_b{bi}_v{v}"
                (out / "images" / sp).mkdir(parents=True, exist_ok=True)
                (out / "labels" / sp).mkdir(parents=True, exist_ok=True)
                ok, buf = cv2.imencode(".jpg", tile, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                if ok:
                    buf.tofile(str(out / "images" / sp / f"{name}.jpg"))
                (out / "labels" / sp / f"{name}.txt").write_text("\n".join(lines), encoding="utf-8")
                cnt[sp] += 1
                for l in lines:
                    hist[sp][NAMES[int(l.split()[0])]] += 1
    (out / "data.yaml").write_text(
        f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n"
        + "".join(f"  {i}: {nm}\n" for i, nm in enumerate(NAMES)), encoding="utf-8")
    sf = ROOT / "data" / "splits.json"
    old = json.loads(sf.read_text(encoding="utf-8")) if sf.exists() else {}
    old["copper"] = parts
    sf.write_text(json.dumps(old, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"пропущено кадров {skipped}, найдено дефектов {ndef} (в среднем {ndef/max(len(srcs)-skipped,1):.2f} на кадр)")
    print("плиток по сплитам:", dict(cnt))
    for sp in parts:
        print(sp, dict(hist[sp]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    main(ap.parse_args().src)