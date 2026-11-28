"""Clean the extracted frames before labelling: paint over static overlays and drop unusable frames.

    .\\.venv\\Scripts\\python.exe prepare_frames.py

Reads dataset\\frames\\<tag>\\*.jpg, writes dataset\\frames_clean\\<tag>\\*.jpg and dataset\\clean_report.txt.
- v2 has a vlog logo card in the top-left corner (x<192, y<345 at 1280x720): painted out so it is never labelled.
- Dropped: black/blank frames, selfie close-ups (one person filling the frame) and title-card-only frames.
"""
import glob
import os

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
DS = os.path.join(ROOT, "dataset")
OVERLAYS = {"v2": [(0, 0, 192, 345)]}  # (x0, y0, x1, y1) at 1280x720
BLOCKED = ()


def main():
    from ultralytics import YOLO
    person_model = YOLO(os.path.join(ROOT, "models", "yolo11n.pt"))
    report = []
    for tag_dir in sorted(glob.glob(os.path.join(DS, "frames", "v*"))):
        tag = os.path.basename(tag_dir)
        out_dir = os.path.join(DS, "frames_clean", tag)
        os.makedirs(out_dir, exist_ok=True)
        kept = dropped = 0
        reasons = {}
        for f in sorted(glob.glob(os.path.join(tag_dir, "*.jpg"))):
            img = cv2.imread(f)
            h, w = img.shape[:2]
            for x0, y0, x1, y1 in OVERLAYS.get(tag, []):
                sx, sy = w / 1280, h / 720
                region = img[int(y0 * sy):int(y1 * sy), int(x0 * sx):int(x1 * sx)]
                img[int(y0 * sy):int(y1 * sy), int(x0 * sx):int(x1 * sx)] = cv2.GaussianBlur(
                    np.full_like(region, int(np.median(img[int(y1 * sy):, :int(x1 * sx)]))), (0, 0), 1)
            reason = None
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            if gray.mean() < 14 or gray.std() < 5:
                reason = "blank/black"
            else:
                r = person_model.predict(img, imgsz=640, conf=0.3, classes=[0], device=0, verbose=False)[0]
                if len(r.boxes) and float(r.boxes.xywhn[:, 2].max() * r.boxes.xywhn[:, 3].max()) > 0.12:
                    reason = "selfie/close-up person"
                elif np.percentile(gray, 95) - np.percentile(gray, 5) < 25 and gray.std() < 14:
                    reason = "featureless (fog wall / title card)"
            if reason:
                dropped += 1
                reasons[reason] = reasons.get(reason, 0) + 1
                continue
            cv2.imwrite(os.path.join(out_dir, os.path.basename(f)), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            kept += 1
        line = f"{tag}: kept {kept}, dropped {dropped} {reasons}"
        print(line)
        report.append(line)
    with open(os.path.join(DS, "clean_report.txt"), "w") as fh:
        fh.write("\n".join(report) + "\n")


if __name__ == "__main__":
    main()
