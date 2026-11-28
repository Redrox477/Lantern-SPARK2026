"""Draft YOLO-format labels for the extracted frames with YOLO-World (text-prompted detector).

These are DRAFTS to be reviewed/corrected, not ground truth.

    .\\.venv\\Scripts\\python.exe draft_labels.py                    # all frames in dataset\\frames
    .\\.venv\\Scripts\\python.exe draft_labels.py --tags v1 --limit 12 --preview   # quick look

Outputs: dataset\\labels_draft\\<tag>\\<frame>.txt (class cx cy w h, normalised) and, with --preview,
dataset\\preview\\<tag>\\<frame>.jpg with numbered boxes.
"""
import argparse
import glob
import os

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
DS = os.path.join(ROOT, "dataset")
CLASSES = ["Dumper", "Excavator", "Wheel loader", "Dozer/Grader", "Drill rig", "Light vehicle", "Person", "Obstacle"]
PROMPTS = {
    0: ["mining dump truck", "haul truck", "dump truck", "dump truck with raised bed", "mining truck"],
    1: ["excavator", "yellow excavator", "hydraulic excavator"],
    2: ["wheel loader", "front end loader"],
    3: ["bulldozer", "motor grader"],
    4: ["drilling rig", "rotary drill rig", "drill machine"],
    5: ["pickup truck", "jeep", "suv"],
    6: ["person"],
}
CLASS_CONF = {6: 0.3}  # people: stricter, poles and posts look person-like in fog
COLORS = [(0, 165, 255), (0, 200, 0), (255, 128, 0), (200, 0, 200), (0, 0, 255), (255, 255, 0), (180, 60, 120), (0, 255, 255)]


def prompt_list():
    names, owner = [], []
    for c, ps in PROMPTS.items():
        for p in ps:
            names.append(p)
            owner.append(c)
    return names, owner


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tags", nargs="*", default=None, help="video tags, e.g. v1 v2 (default: all)")
    p.add_argument("--conf", type=float, default=0.12)
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--limit", type=int, default=0, help="only first N frames per tag, spread evenly")
    p.add_argument("--preview", action="store_true")
    p.add_argument("--weights", default=os.path.join(ROOT, "models", "yolov8s-worldv2.pt"))
    a = p.parse_args()

    from ultralytics import YOLOWorld
    names, owner = prompt_list()
    model = YOLOWorld(a.weights)
    model.set_classes(names)

    tags = a.tags or sorted(os.path.basename(d) for d in glob.glob(os.path.join(DS, "frames_clean", "v*")))
    for tag in tags:
        frames = sorted(glob.glob(os.path.join(DS, "frames_clean", tag, "*.jpg")))
        if a.limit:
            frames = frames[::max(1, len(frames) // a.limit)][:a.limit]
        lab_dir = os.path.join(DS, "labels_draft", tag)
        os.makedirs(lab_dir, exist_ok=True)
        if a.preview:
            os.makedirs(os.path.join(DS, "preview", tag), exist_ok=True)
        n_boxes = 0
        for f in frames:
            img = cv2.imread(f)
            h, w = img.shape[:2]
            r = model.predict(img, imgsz=a.imgsz, conf=a.conf, device=0, verbose=False)[0]
            dets = []
            for (x0, y0, x1, y1), c, s in zip(r.boxes.xyxyn.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                if s < CLASS_CONF.get(owner[int(c)], 0):
                    continue
                dets.append((np.array([x0, y0, x1, y1]), owner[int(c)], float(s)))
            keep = []
            for d in sorted(dets, key=lambda t: -t[2]):  # class-agnostic NMS: one label per object
                if all(iou(d[0], k[0]) < 0.5 for k in keep):
                    keep.append(d)
            stem = os.path.splitext(os.path.basename(f))[0]
            with open(os.path.join(lab_dir, stem + ".txt"), "w") as fh:
                for (x0, y0, x1, y1), c, s in keep:
                    fh.write(f"{c} {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f}\n")
            n_boxes += len(keep)
            if a.preview:
                vis = img.copy()
                for i, ((x0, y0, x1, y1), c, s) in enumerate(keep):
                    p1, p2 = (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h))
                    cv2.rectangle(vis, p1, p2, COLORS[c], 3)
                    cv2.putText(vis, f"{i}:{CLASSES[c]} {s:.2f}", (p1[0] + 3, max(18, p1[1] + 20)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLORS[c], 2, cv2.LINE_AA)
                cv2.imwrite(os.path.join(DS, "preview", tag, stem + ".jpg"), vis)
        print(f"{tag}: {len(frames)} frames, {n_boxes} draft boxes")
    with open(os.path.join(DS, "classes.txt"), "w") as fh:
        fh.write("\n".join(CLASSES) + "\n")


if __name__ == "__main__":
    main()
