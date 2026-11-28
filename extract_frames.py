"""Sample frames from the mine-site videos for labelling / YOLO training.

    .\\.venv\\Scripts\\python.exe extract_frames.py                 # every video in .\\foggy minesite, 1 frame/s
    .\\.venv\\Scripts\\python.exe extract_frames.py --every 0.5 --min-diff 6

Frames go to dataset\\frames\\<video_tag>\\<tag>_<seconds>.jpg. Near-duplicate and blank frames are skipped.
Keep whole videos in either train or val later (split by video) so validation numbers stay honest.
"""
import argparse
import glob
import os

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
VIDEOS = os.path.join(ROOT, "foggy minesite")
OUT = os.path.join(ROOT, "dataset", "frames")


def signature(img):
    return cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (48, 27), interpolation=cv2.INTER_AREA).astype(np.float32)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", default=VIDEOS)
    p.add_argument("--out", default=OUT)
    p.add_argument("--every", type=float, default=1.0, help="seconds between sampled frames")
    p.add_argument("--min-diff", type=float, default=4.0, help="mean abs difference (0-255) vs last kept frame")
    p.add_argument("--min-sharp", type=float, default=0.0, help="drop frames with Laplacian variance below this (0 = off; fog is naturally low)")
    a = p.parse_args()

    files = sorted(f for e in ("*.mp4", "*.mov", "*.avi", "*.mkv") for f in glob.glob(os.path.join(a.src, e)))
    if not files:
        raise SystemExit(f"No videos in {a.src}")
    for i, f in enumerate(files, 1):
        tag = f"v{i}"
        cap = cv2.VideoCapture(f)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        out_dir = os.path.join(a.out, tag)
        os.makedirs(out_dir, exist_ok=True)
        step = max(1, int(round(fps * a.every)))
        kept, last = 0, None
        for idx in range(0, n, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                break
            sig = signature(frame)
            if last is not None and np.abs(sig - last).mean() < a.min_diff:
                continue
            if a.min_sharp and cv2.Laplacian(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var() < a.min_sharp:
                continue
            last = sig
            cv2.imwrite(os.path.join(out_dir, f"{tag}_{idx / fps:07.2f}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            kept += 1
        print(f"{tag}: {os.path.basename(f)} -> {kept} frames kept of {n // step} sampled ({n / fps:.0f}s)")
    with open(os.path.join(os.path.dirname(a.out), "video_tags.txt"), "w", encoding="utf-8") as fh:
        fh.writelines(f"v{i}\t{os.path.basename(f)}\n" for i, f in enumerate(files, 1))


if __name__ == "__main__":
    main()
