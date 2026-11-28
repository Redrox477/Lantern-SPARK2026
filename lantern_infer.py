"""Feed one raw foggy photo -> dehaze -> SSD-MobileNet -> annotated output.

Usage:
    .\\.venv\\Scripts\\python.exe lantern_infer.py path\\to\\foggy.jpg
    .\\.venv\\Scripts\\python.exe lantern_infer.py foggy.jpg --method dcp --thr 0.3
"""
import argparse
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2
import numpy as np

import lantern_sim as sim

COCO = {
    1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 5: "airplane", 6: "bus", 7: "train", 8: "truck",
    9: "boat", 10: "traffic light", 11: "fire hydrant", 13: "stop sign", 14: "parking meter", 15: "bench",
    16: "bird", 17: "cat", 18: "dog", 19: "horse", 20: "sheep", 21: "cow", 22: "elephant", 23: "bear",
    24: "zebra", 25: "giraffe", 27: "backpack", 28: "umbrella", 31: "handbag", 32: "tie", 33: "suitcase",
    34: "frisbee", 35: "skis", 36: "snowboard", 37: "sports ball", 38: "kite", 39: "baseball bat",
    40: "baseball glove", 41: "skateboard", 42: "surfboard", 43: "tennis racket", 44: "bottle",
    46: "wine glass", 47: "cup", 48: "fork", 49: "knife", 50: "spoon", 51: "bowl", 52: "banana", 53: "apple",
    54: "sandwich", 55: "orange", 56: "broccoli", 57: "carrot", 58: "hot dog", 59: "pizza", 60: "donut",
    61: "cake", 62: "chair", 63: "couch", 64: "potted plant", 65: "bed", 67: "dining table", 70: "toilet",
    72: "tv", 73: "laptop", 74: "mouse", 75: "remote", 76: "keyboard", 77: "cell phone", 78: "microwave",
    79: "oven", 80: "toaster", 81: "sink", 82: "refrigerator", 84: "book", 85: "clock", 86: "vase",
    87: "scissors", 88: "teddy bear", 89: "hair drier", 90: "toothbrush",
}


def nms(boxes, classes, scores, iou_thr=0.6):
    """Class-agnostic NMS: SSD emits one box per class, so keep only the best label per object."""
    kept = []
    for i in np.argsort(-scores):
        if all(sim._iou(boxes[i], boxes[j]) < iou_thr for j in kept):
            kept.append(i)
    kept = np.array(kept, dtype=int)
    return boxes[kept], classes[kept], scores[kept]


def _detect_once(model, img_bgr, thr):
    import tensorflow as tf
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    d = model(tf.convert_to_tensor(rgb[None], dtype=tf.uint8))
    scores = d["detection_scores"][0].numpy()
    keep = scores >= thr
    return (d["detection_boxes"][0].numpy()[keep],
            d["detection_classes"][0].numpy()[keep].astype(int),
            scores[keep])


def detect(model, img_bgr, thr, tiles=1):
    """SSD resizes to 320x320, so small/distant objects vanish. tiles>1 also runs on a tiles x tiles
    grid of overlapping zoomed crops and merges the results with the full-frame pass."""
    h, w = img_bgr.shape[:2]
    all_b, all_c, all_s = [], [], []
    b, c, s = _detect_once(model, img_bgr, thr)
    all_b.append(b), all_c.append(c), all_s.append(s)
    if tiles > 1:
        tw, th = int(w / tiles * 1.4), int(h / tiles * 1.4)
        xs = np.linspace(0, w - tw, tiles).astype(int)
        ys = np.linspace(0, h - th, tiles).astype(int)
        for y0 in ys:
            for x0 in xs:
                b, c, s = _detect_once(model, img_bgr[y0:y0 + th, x0:x0 + tw], thr)
                if len(s):
                    b = np.stack([(b[:, 0] * th + y0) / h, (b[:, 1] * tw + x0) / w,
                                  (b[:, 2] * th + y0) / h, (b[:, 3] * tw + x0) / w], axis=1)
                all_b.append(b), all_c.append(c), all_s.append(s)
    boxes = np.concatenate(all_b) if any(len(x) for x in all_b) else np.zeros((0, 4))
    classes, scores = np.concatenate(all_c), np.concatenate(all_s)
    return nms(boxes, classes, scores)


def trim_borders(img):
    """Remove uniform side bars (e.g. from screenshots) and pure-black top/bottom bars."""
    h, w = img.shape[:2]
    col_std = img.reshape(h, w, -1).std(axis=0).mean(axis=1)
    cols = np.where(col_std > 12)[0]
    x0, x1 = (cols[0], cols[-1] + 1) if len(cols) else (0, w)
    row_mean = img.mean(axis=(1, 2))
    rows = np.where(row_mean > 20)[0]
    y0, y1 = (rows[0], rows[-1] + 1) if len(rows) else (0, h)
    return img[y0:y1, x0:x1]


def crop_fractions(img, spec):
    l, t, r, b = (float(v) for v in spec.split(","))
    h, w = img.shape[:2]
    return img[int(t * h):int(h - b * h), int(l * w):int(w - r * w)]


VEHICLE_IDS = {1, 2, 3, 4, 6, 7, 8}



def draw(img, boxes, classes, scores, title):
    vis = img.copy()
    h, w = vis.shape[:2]
    for b, c, s in zip(boxes, classes, scores):
        p1, p2 = (int(b[1] * w), int(b[0] * h)), (int(b[3] * w), int(b[2] * h))
        label = f"{COCO.get(c, f'class{c}')} {s:.2f}"
        cv2.rectangle(vis, p1, p2, (0, 255, 0), 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        y = max(p1[1], th + 8)
        cv2.rectangle(vis, (p1[0], y - th - 8), (p1[0] + tw + 6, y), (0, 255, 0), -1)
        cv2.putText(vis, label, (p1[0] + 3, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
    cv2.rectangle(vis, (0, 0), (w, 30), (0, 0, 0), -1)
    cv2.putText(vis, f"{title}  ({len(scores)} detections)", (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return vis


def report(title, boxes, classes, scores):
    print(f"\n{title}: {len(scores)} detections")
    for b, c, s in sorted(zip(boxes, classes, scores), key=lambda t: -t[2]):
        print(f"  {COCO.get(c, f'class{c}'):<14} score={s:.2f}  box(ymin,xmin,ymax,xmax)={np.round(b, 3).tolist()}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("image", help="path to the raw foggy photo")
    p.add_argument("--method", default="cisacc", choices=[k for k in sim.ENHANCERS if k != "foggy_raw"],
                   help="dehazing method (default: cisacc)")
    p.add_argument("--model", default=sim.DEFAULT_MODEL)
    p.add_argument("--thr", type=float, default=0.4, help="detection score threshold (dehazed noise gives junk boxes below ~0.3)")
    p.add_argument("--tiles", type=int, default=3, help="also run SSD on a NxN grid of zoomed crops (1 = off)")
    p.add_argument("--crop", default=None,
                   help="trim fractions left,top,right,bottom, e.g. 0,0.06,0.14,0.1 to cut phone UI")
    p.add_argument("--vehicles-only", action="store_true", help="keep only person/vehicle classes")
    p.add_argument("--max-width", type=int, default=1280, help="downscale wide photos before processing")
    p.add_argument("--out", default=sim.OUT)
    a = p.parse_args()

    raw = cv2.imread(a.image)
    if raw is None:
        raise SystemExit(f"Cannot read image: {a.image}")
    raw = trim_borders(raw)
    if a.crop:
        raw = crop_fractions(raw, a.crop)
    if raw.shape[1] > a.max_width:
        s = a.max_width / raw.shape[1]
        raw = cv2.resize(raw, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)

    import tensorflow as tf
    model = tf.saved_model.load(a.model)
    detect(model, raw, 1.0)  # warm-up

    def run(img):
        b, c, s = detect(model, img, a.thr, a.tiles)
        if a.vehicles_only and len(s):
            k = np.isin(c, list(VEHICLE_IDS))
            b, c, s = b[k], c[k], s[k]
        return b, c, s

    t0 = time.perf_counter()
    enhanced = sim.ENHANCERS[a.method](raw)
    t_enh = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    det_raw = run(raw)
    t_raw = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    det_enh = run(enhanced)
    t_det = (time.perf_counter() - t0) * 1000

    print(f"Image {a.image}  ({raw.shape[1]}x{raw.shape[0]})")
    print(f"Dehaze [{a.method}] {t_enh:.0f} ms | SSD on raw {t_raw:.0f} ms | SSD on dehazed {t_det:.0f} ms "
          f"| pipeline total {t_enh + t_det:.0f} ms")
    report("RAW foggy photo -> SSD-MobileNet", *det_raw)
    report(f"DEHAZED ({a.method}) -> SSD-MobileNet", *det_enh)

    os.makedirs(a.out, exist_ok=True)
    stem = os.path.splitext(os.path.basename(a.image))[0]
    vis_raw = draw(raw, *det_raw, "RAW + SSD")
    vis_enh = draw(enhanced, *det_enh, f"{a.method.upper()} + SSD")
    cv2.imwrite(os.path.join(a.out, f"{stem}_raw_ssd.jpg"), vis_raw)
    cv2.imwrite(os.path.join(a.out, f"{stem}_{a.method}_ssd.jpg"), vis_enh)
    both = os.path.join(a.out, f"{stem}_compare.jpg")
    cv2.imwrite(both, np.hstack([vis_raw, vis_enh]))
    print(f"\nSaved: {both}")


if __name__ == "__main__":
    main()
