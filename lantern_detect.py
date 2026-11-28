"""YOLO11 (or SSD) boxes + trained mining-vehicle classifier + fog level on a foggy site photo.

Pipeline: trim UI bars -> dehaze (CISACC) -> YOLO11 proposes vehicle boxes on raw + dehazed -> every box is
re-labelled by the classifier trained on the Kaggle vehicle set (train_classifier.py) -> background boxes
rejected -> merged -> drawn with the fog level and radar-priority banner.

    .\\.venv\\Scripts\\python.exe lantern_detect.py                       # every image in .\\input, YOLO11n
    .\\.venv\\Scripts\\python.exe lantern_detect.py input\\a.jpg --weights models\\yolo11s.pt
    .\\.venv\\Scripts\\python.exe lantern_detect.py --detector ssd        # old SSD-MobileNet V2 path
    .\\.venv\\Scripts\\python.exe lantern_detect.py --no-dehaze           # fastest: YOLO on the raw frame only
"""
import argparse
import glob
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2
import numpy as np

import lantern_sim as sim
import lantern_infer as inf
import lantern_fog as fogmod
from train_classifier import CLASSES, BG, SIZE, OUT as CLS_PATH

LABELS = CLASSES + ["Person"]
PERSON = len(CLASSES)
COLORS = [(0, 0, 255), (255, 0, 255), (0, 200, 255), (0, 255, 0), (255, 128, 0), (255, 255, 0), (128, 255, 128),
          (0, 0, 0), (200, 0, 120)]
INPUT = os.path.join(sim.ROOT, "input")


COCO_PERSON, COCO_CAR, COCO_MOTO, COCO_BUS, COCO_TRUCK = 1, 3, 4, 6, 8
VEHICLE_COCO = {COCO_PERSON, COCO_CAR, COCO_MOTO, COCO_BUS, COCO_TRUCK}
JEEP, DUMPER = CLASSES.index("Jeep"), CLASSES.index("Dumper/Haul truck")


def prior(coco_cls):
    """How plausible each of our 7 classes is given the COCO label the detector gave the box. The detector's
    own label is the strong cue; the classifier only overrides it when it is very confident."""
    w = np.full(len(CLASSES), 0.1, np.float32)
    if coco_cls == COCO_CAR:
        w[JEEP] = 1.0
    else:  # truck / bus: mining haul trucks are COCO 'truck'
        w[DUMPER] = 1.0
        w[[CLASSES.index(n) for n in ("Excavator", "Loader", "Grader", "Drill machine", "Dragline")]] = 0.3
    return w


def proposals(model, imgs, thr, tiles):
    """SSD vehicle boxes (normalised y0,x0,y1,x1) with their COCO class, pooled over the given renderings."""
    out = []
    for img in imgs:
        b, c, s = inf.detect(model, img, thr, tiles)
        out += [(bb, int(cc), float(ss)) for bb, cc, ss in zip(b, c, s) if int(cc) in VEHICLE_COCO]
    return out


def yolo_proposals(model, imgs, thr, imgsz):
    """YOLO boxes of every COCO class in the same (box, SSD-style COCO id, score) form as proposals().
    Non-vehicle classes are kept too: in fog YOLO calls a loader an 'airplane' or 'tv'."""
    out = []
    for img in imgs:
        r = model.predict(img, imgsz=imgsz, conf=thr, device=0, half=True, verbose=False)[0]
        for (x0, y0, x1, y1), c, s in zip(r.boxes.xyxyn.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            out.append((np.array([y0, x0, y1, x1]), int(c) + 1, float(s)))  # +1: SSD ids are 1-based
    return out


def crop(img, b, pad=0.08):
    h, w = img.shape[:2]
    y0, x0, y1, x1 = b
    ph, pw = (y1 - y0) * pad, (x1 - x0) * pad
    y0, y1 = int(max(0, y0 - ph) * h), int(min(1, y1 + ph) * h)
    x0, x1 = int(max(0, x0 - pw) * w), int(min(1, x1 + pw) * w)
    if y1 - y0 < 8 or x1 - x0 < 8:
        return None
    c = img[y0:y1, x0:x1]
    return cv2.cvtColor(cv2.resize(c, (SIZE, SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def load_classifier():
    """Compiled inference function (batch size free) - much lower per-call overhead than model.predict."""
    import tensorflow as tf
    model = tf.keras.models.load_model(CLS_PATH)
    return tf.function(lambda x: model(x, training=False),
                       input_signature=[tf.TensorSpec((None, SIZE, SIZE, 3), tf.float32)])


def classify(cls, imgs, boxes, reduce="mean"):
    """Class probabilities per box over the raw/enhanced crops: mean (default) or per-class max over views."""
    views = np.zeros((len(imgs), len(boxes), len(CLASSES)), np.float32)
    for v, img in enumerate(imgs):
        crops = [crop(img, b) for b in boxes]
        ok = [i for i, c in enumerate(crops) if c is not None]
        if ok:
            views[v, ok] = cls(np.stack([crops[i] for i in ok]).astype(np.float32)).numpy()
    if reduce == "max":  # judge the box from the view where it looks most like a vehicle (haze can hide it in others)
        best = views[:, :, :BG].max(axis=2).argmax(axis=0)
        return views[best, np.arange(len(boxes))]
    return views.mean(axis=0)


def overlap(bi, bj):
    iy0, ix0 = max(bi[0], bj[0]), max(bi[1], bj[1])
    iy1, ix1 = min(bi[2], bj[2]), min(bi[3], bj[3])
    inter = max(0, iy1 - iy0) * max(0, ix1 - ix0)
    ai, aj = (bi[2] - bi[0]) * (bi[3] - bi[1]), (bj[2] - bj[0]) * (bj[3] - bj[1])
    return inter / (ai + aj - inter + 1e-9), inter / (min(ai, aj) + 1e-9)


def merge(boxes, scores, labels, iou_thr=0.45):
    """One box per object: drop a box that overlaps a better one (any label) by IoU, or that sits inside a
    better box with the same label."""
    kept = []
    for i in np.argsort(-scores):
        for j in kept:
            iou, contain = overlap(boxes[i], boxes[j])
            if iou > iou_thr or (labels[i] == labels[j] and contain > 0.7):
                break
        else:
            kept.append(i)
    return kept


def draw(img, dets, title):
    vis = img.copy()
    h, w = vis.shape[:2]
    for b, c, s in dets:
        p1, p2 = (int(b[1] * w), int(b[0] * h)), (int(b[3] * w), int(b[2] * h))
        col = COLORS[c]
        label = f"{LABELS[c]} {s * 100:.0f}%"
        cv2.rectangle(vis, p1, p2, col, 3)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        y = max(p1[1], th + 42)  # keep the label clear of the 30 px title bar
        cv2.rectangle(vis, (min(p1[0], max(0, w - tw - 8)), y - th - 10), (min(p1[0], max(0, w - tw - 8)) + tw + 8, y), col, -1)
        cv2.putText(vis, label, (min(p1[0], max(0, w - tw - 8)) + 4, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.rectangle(vis, (0, 0), (w, 30), (0, 0, 0), -1)
    cv2.putText(vis, f"{title}  ({len(dets)} detections)", (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return vis


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("images", nargs="*")
    p.add_argument("--method", default="cisacc", choices=[k for k in sim.ENHANCERS if k != "foggy_raw"])
    p.add_argument("--detector", default="yolo", choices=["yolo", "ssd"])
    p.add_argument("--weights", default=os.path.join(sim.ROOT, "models", "yolo11n.pt"), help="YOLO weights (.pt)")
    p.add_argument("--imgsz", type=int, default=640, help="YOLO input size")
    p.add_argument("--no-dehaze", action="store_true", help="run the detector on the raw frame only (faster)")
    p.add_argument("--ssd-thr", type=float, default=0.1, help="detector proposal threshold (low: partly hidden vehicles score 0.1-0.3)")
    p.add_argument("--thr", type=float, default=0.1, help="min final score (detector score x class probability)")
    p.add_argument("--person-thr", type=float, default=0.4, help="min detector score for a Person box (people are small, so false positives are likelier)")
    p.add_argument("--other-thr", type=float, default=0.55, help="classifier prob needed to accept a box YOLO gave a non-vehicle COCO label (+0.15 for small boxes)")
    p.add_argument("--override", type=float, default=0.9, help="classifier prob needed to overrule the detector's Jeep/Dumper label")
    p.add_argument("--tiles", type=int, default=1, help="SSD only: NxN zoomed tiles for distant vehicles (1 = off)")
    p.add_argument("--crop", default=None)
    p.add_argument("--max-width", type=int, default=1280)
    p.add_argument("--out", default=sim.OUT)
    a = p.parse_args()

    files = a.images or sorted(f for e in ("*.jpg", "*.jpeg", "*.png", "*.webp") for f in glob.glob(os.path.join(INPUT, e)))
    if not files:
        raise SystemExit(f"No images. Put photos in {INPUT} or pass paths.")

    import tensorflow as tf
    cls = load_classifier()
    if a.detector == "yolo":
        from ultralytics import YOLO
        yolo = YOLO(a.weights)
        yolo.predict(np.zeros((a.imgsz, a.imgsz, 3), np.uint8), imgsz=a.imgsz, device=0, half=True, verbose=False)  # warm-up
        detect_boxes = lambda imgs: yolo_proposals(yolo, imgs, min(a.ssd_thr, 0.05), a.imgsz)
    else:
        ssd = tf.saved_model.load(sim.DEFAULT_MODEL)
        detect_boxes = lambda imgs: proposals(ssd, imgs, a.ssd_thr, a.tiles)
    os.makedirs(a.out, exist_ok=True)

    for f in files:
        raw = cv2.imread(f)
        if raw is None:
            print(f"{f}: unreadable")
            continue
        raw = inf.trim_borders(raw)
        if a.crop:
            raw = inf.crop_fractions(raw, a.crop)
        if raw.shape[1] > a.max_width:
            s = a.max_width / raw.shape[1]
            raw = cv2.resize(raw, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        t0 = time.perf_counter()
        dehazed = raw if a.no_dehaze else sim.ENHANCERS[a.method](raw)
        contrast = sim.clahe_baseline(raw)  # cheap extra view: finds vehicles that the dehazer over-processes
        t_dehaze = (time.perf_counter() - t0) * 1000
        imgs = [raw, contrast] if a.no_dehaze else [dehazed, raw, contrast]

        t0 = time.perf_counter()
        cand = detect_boxes(imgs)
        t_det = (time.perf_counter() - t0) * 1000
        h_px, w_px = raw.shape[:2]
        area = lambda b: (b[2] - b[0]) * (b[3] - b[1])
        cand = [(np.clip(b, 0, 1), c, s) for b, c, s in cand]
        # people: stricter score and an upright-human aspect ratio, because poles/edges/artefacts look person-like
        people = [(b, s) for b, c, s in cand if c == COCO_PERSON and area(b) > 0.001 and s >= a.person_thr
                  and 0.8 <= ((b[2] - b[0]) * h_px) / max(1.0, (b[3] - b[1]) * w_px) <= 5.0]
        # anything else COCO named (airplane, tv, train...) may still be a mining machine: let the classifier judge.
        # Small (distant) boxes are allowed but must clear a higher classifier bar.
        others = [(b, c, s) for b, c, s in cand if c not in VEHICLE_COCO and area(b) > 0.004]
        cand = [(b, c, s) for b, c, s in cand if c in VEHICLE_COCO and c != COCO_PERSON
                and s >= a.ssd_thr and area(b) > 0.004]
        t0 = time.perf_counter()
        probs = classify(cls, imgs, [b for b, _, _ in cand]) if cand else np.zeros((0, len(CLASSES)))
        probs_o = classify(cls, imgs, [b for b, _, _ in others], "max") if others else np.zeros((0, len(CLASSES)))
        t_cls = (time.perf_counter() - t0) * 1000
        labels, scores, kept_boxes = [], [], []
        for (b, coco_c, det_s), p in zip(cand, probs):
            if p[BG] > 0.6:
                continue
            q = p[:BG] * prior(coco_c)[:BG]
            q = q / (q.sum() + 1e-9)
            default = JEEP if coco_c == COCO_CAR else DUMPER
            if int(q.argmax()) != default and q.max() < a.override:
                labels.append(default)  # classifier not sure enough to contradict the detector
                scores.append(det_s)
            else:
                labels.append(int(q.argmax()))
                scores.append(det_s * float(q.max()))
            kept_boxes.append(b)
        # boxes nested inside each other are one object: tightest box, label from the pooled classifier evidence
        clusters = []  # [box, [prob vectors]]
        valid = [(b, p) for (b, _, _), p in zip(others, probs_o)
                 if p[BG] < 0.3 and p[:BG].max() >= (a.other_thr if area(b) >= 0.02 else a.other_thr + 0.15)]
        for b, p in sorted(valid, key=lambda t: area(t[0])):
            for cl in clusters:
                if overlap(b, cl[0])[1] > 0.7:
                    cl[1].append(p[:BG])
                    break
            else:
                clusters.append([b, [p[:BG]]])
        for b, ps in clusters:
            mean_p = np.mean(ps, axis=0)
            labels.append(int(mean_p.argmax()))
            scores.append(float(mean_p.max()))
            kept_boxes.append(b)
        for b, s in people:  # people go straight from the detector: the Kaggle classifier has no person class
            labels.append(PERSON)
            scores.append(s)
            kept_boxes.append(b)
        scores = np.array(scores)
        k2 = merge(kept_boxes, scores, labels) if len(scores) else []
        dets = [(kept_boxes[i], labels[i], float(scores[i])) for i in k2 if scores[i] >= a.thr]

        print(f"\n{os.path.basename(f)}: {len(cand) + len(others) + len(people)} {a.detector.upper()} proposals -> {len(dets)} detections")
        print(f"  timing: dehaze {t_dehaze:.0f} ms | {a.detector} {t_det:.0f} ms | classifier {t_cls:.0f} ms")
        for b, c, s in sorted(dets, key=lambda t: -t[2]):
            print(f"  {LABELS[c]:<18}{s * 100:5.1f}%  box(y0,x0,y1,x1)={np.round(b, 3).tolist()}")
        fog = fogmod.estimate(raw)
        decision = fogmod.radar_decision(fog, *fogmod.forward_scores(
            [((b[2] - b[0]) * (b[3] - b[1]), c == PERSON, s) for b, c, s in dets]))
        print(f"  FOG: {fog['level']} (extinction {fog['extinction_pct']:.0f}%, est. visibility {fog['visibility']})")
        print(f"  SENSOR: {decision[0]} - {decision[1]}")
        stem = os.path.splitext(os.path.basename(f))[0]
        outp = os.path.join(a.out, f"{stem}_detect.jpg")
        panels = [draw(raw, dets, "RAW foggy photo"), draw(dehazed, dets, f"{a.method.upper()} dehazed")]
        panels[0] = fogmod.banner(panels[0], fog, decision)
        panels[1] = fogmod.banner(panels[1], fog, decision)
        cv2.imwrite(outp, np.hstack(panels))
        print("  saved", outp)


if __name__ == "__main__":
    main()
