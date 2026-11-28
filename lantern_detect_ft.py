"""Run the fine-tuned mine-site YOLO model (models\\lantern_yolo.pt) on foggy images or a video.

    .\\.venv\\Scripts\\python.exe lantern_detect_ft.py                       # every image in .\\input
    .\\.venv\\Scripts\\python.exe lantern_detect_ft.py input\\a.jpg
    .\\.venv\\Scripts\\python.exe lantern_detect_ft.py --video "foggy minesite\\clip.mp4" --every 3

Pipeline: dehaze (CISACC) -> YOLO -> boxes + class names straight from the trained model (no COCO heuristics, no
separate classifier) -> fog level + radar-priority banner.
--view raw|dehazed|both   which image(s) the detector sees (both = merge, slower, +recall in light fog)
"""
import argparse
import glob
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2
import numpy as np

import lantern_fog as fogmod
import lantern_infer as inf
import lantern_sim as sim

CLASSES = ["Dumper", "Excavator", "Wheel loader", "Dozer/Grader", "Drill rig", "Light vehicle", "Person", "Obstacle"]
PERSON = 6
COLORS = [(0, 165, 255), (0, 200, 0), (255, 128, 0), (200, 0, 200), (0, 0, 255), (255, 255, 0), (180, 60, 120), (0, 255, 255)]
INPUT = os.path.join(sim.ROOT, "input")


def text_color(bgr):
    b, g, r = bgr
    return (0, 0, 0) if 0.114 * b + 0.587 * g + 0.299 * r > 130 else (255, 255, 255)


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def merge(dets, thr=0.5):
    """dets: (xyxy normalised, class, score). Same-class duplicates from different views are merged (best score)."""
    keep = []
    for d in sorted(dets, key=lambda t: -t[2]):
        if all(not (d[1] == k[1] and iou(d[0], k[0]) > thr) for k in keep):
            keep.append(d)
    return keep


def predict(model, imgs, conf, imgsz):
    out = []
    for img in imgs:
        r = model.predict(img, imgsz=imgsz, conf=conf, device=0, half=True, verbose=False)[0]
        out += [(b, int(c), float(s)) for b, c, s in
                zip(r.boxes.xyxyn.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy())]
    return merge(out) if len(imgs) > 1 else out


def draw(img, dets, title):
    vis = img.copy()
    h, w = vis.shape[:2]
    for (x0, y0, x1, y1), c, s in dets:
        p1, p2 = (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h))
        cv2.rectangle(vis, p1, p2, COLORS[c], 3)
        label = f"{CLASSES[c]} {s * 100:.0f}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        y = max(p1[1], th + 42)
        x = min(p1[0], max(0, w - tw - 8))
        cv2.rectangle(vis, (x, y - th - 10), (x + tw + 8, y), COLORS[c], -1)
        cv2.putText(vis, label, (x + 4, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, text_color(COLORS[c]), 2, cv2.LINE_AA)
    cv2.rectangle(vis, (0, 0), (w, 30), (0, 0, 0), -1)
    cv2.putText(vis, f"{title}  ({len(dets)} detections)", (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return vis


def process(model, raw, a):
    """Returns (detections, dehazed image, fog dict, timing dict)."""
    t = {}
    t0 = time.perf_counter()
    if a.view == "raw":
        dehazed = raw
    elif a.dehaze_width and raw.shape[1] > a.dehaze_width:  # cheaper dehaze on a downscaled frame
        s = a.dehaze_width / raw.shape[1]
        small = cv2.resize(raw, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        dehazed = cv2.resize(sim.ENHANCERS[a.method](small), (raw.shape[1], raw.shape[0]), interpolation=cv2.INTER_LINEAR)
    else:
        dehazed = sim.ENHANCERS[a.method](raw)
    t["dehaze"] = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    imgs = {"raw": [raw], "dehazed": [dehazed], "both": [dehazed, raw]}[a.view]
    dets = predict(model, imgs, a.conf, a.imgsz)
    t["yolo"] = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    fog = fogmod.estimate(raw)
    t["fog"] = (time.perf_counter() - t0) * 1000
    return dets, dehazed, fog, t


def prep(raw, max_width):
    if raw.shape[1] > max_width:
        s = max_width / raw.shape[1]
        raw = cv2.resize(raw, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return raw


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("images", nargs="*")
    p.add_argument("--video", default=None)
    p.add_argument("--every", type=int, default=1, help="video: process every Nth frame")
    p.add_argument("--weights", default=os.path.join(sim.ROOT, "models", "lantern_yolo.pt"))
    p.add_argument("--view", default="dehazed", choices=["raw", "dehazed", "both"])
    p.add_argument("--method", default="cisacc", choices=[k for k in sim.ENHANCERS if k != "foggy_raw"])
    p.add_argument("--dehaze-width", type=int, default=0, help="dehaze at this width then upscale (e.g. 640): ~4x faster")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--max-width", type=int, default=1280)
    p.add_argument("--out", default=sim.OUT)
    a = p.parse_args()

    from ultralytics import YOLO
    model = YOLO(a.weights)
    model.predict(np.zeros((a.imgsz, a.imgsz, 3), np.uint8), imgsz=a.imgsz, device=0, half=True, verbose=False)
    os.makedirs(a.out, exist_ok=True)

    if a.video:
        cap = cv2.VideoCapture(a.video)
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
        stem = os.path.splitext(os.path.basename(a.video))[0]
        outp = os.path.join(a.out, f"{stem}_detect.mp4")
        writer, n, t_all = None, 0, 0.0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            n += 1
            if (n - 1) % a.every:
                continue
            raw = prep(frame, a.max_width)
            t0 = time.perf_counter()
            dets, dehazed, fog, t = process(model, raw, a)
            t_all += time.perf_counter() - t0
            decision = fogmod.radar_decision(fog, *fogmod.forward_scores(
                [((b[2] - b[0]) * (b[3] - b[1]), c == PERSON, s) for b, c, s in dets]))
            vis = fogmod.banner(draw(dehazed, dets, f"{a.method.upper()} + YOLO"), fog, decision)
            if writer is None:
                writer = cv2.VideoWriter(outp, cv2.VideoWriter_fourcc(*"mp4v"), fps_in / a.every, (vis.shape[1], vis.shape[0]))
            writer.write(vis)
        if writer:
            writer.release()
        done = max(1, n // a.every)
        print(f"{n} frames read, {done} processed -> {outp}\n  avg {t_all / done * 1000:.0f} ms/frame = {done / t_all:.1f} FPS "
              f"(dehaze+YOLO+fog, view={a.view}, dehaze-width={a.dehaze_width or 'full'})")
        return

    files = a.images or sorted(f for e in ("*.jpg", "*.jpeg", "*.png", "*.webp") for f in glob.glob(os.path.join(INPUT, e)))
    if not files:
        raise SystemExit(f"No images. Put photos in {INPUT}, pass paths, or use --video.")
    for f in files:
        raw = cv2.imdecode(np.fromfile(f, dtype=np.uint8), cv2.IMREAD_COLOR)
        if raw is None:
            print(f"{f}: unreadable")
            continue
        raw = prep(inf.trim_borders(raw), a.max_width)
        dets, dehazed, fog, t = process(model, raw, a)
        decision = fogmod.radar_decision(fog, *fogmod.forward_scores(
            [((b[2] - b[0]) * (b[3] - b[1]), c == PERSON, s) for b, c, s in dets]))
        print(f"\n{os.path.basename(f)}: {len(dets)} detections   "
              f"(dehaze {t['dehaze']:.0f} ms | yolo {t['yolo']:.0f} ms | fog {t['fog']:.0f} ms)")
        for (x0, y0, x1, y1), c, s in sorted(dets, key=lambda d: -d[2]):
            print(f"  {CLASSES[c]:<14}{s * 100:5.1f}%  box(x0,y0,x1,y1)=[{x0:.3f}, {y0:.3f}, {x1:.3f}, {y1:.3f}]")
        print(f"  FOG: {fog['level']} (extinction {fog['extinction_pct']:.0f}%)   SENSOR: {decision[0]} - {decision[1]}")
        panels = [fogmod.banner(draw(raw, dets, "RAW"), fog, decision),
                  fogmod.banner(draw(dehazed, dets, f"{a.method.upper()} dehazed"), fog, decision)]
        stem = os.path.splitext(os.path.basename(f))[0]
        outp = os.path.join(a.out, f"{stem}_ft.jpg")
        cv2.imwrite(outp, np.hstack(panels))
        print("  saved", outp)


if __name__ == "__main__":
    main()
