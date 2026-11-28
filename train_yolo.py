"""Fine-tune YOLO11 on the reviewed mine-site frames and report held-out accuracy on raw AND dehazed frames.

    .\\.venv\\Scripts\\python.exe train_yolo.py                 # YOLO11s, 640 px, 80 epochs
    .\\.venv\\Scripts\\python.exe train_yolo.py --model yolo11n --epochs 100

Data : dataset\\frames_clean + dataset\\frames_dehazed (same boxes, dataset\\labels\\<tag>\\*.txt); only frames you
       reviewed (dataset\\reviewed.txt) are used.
Split: by time blocks inside each video, with a gap, so near-identical neighbouring frames never straddle train/val.
       v3 (a compilation reusing v1 scenes) joins training only if a frame is not a near-duplicate of any val frame.
Train: raw + dehazed copy of every training frame.   Val: reported separately for raw and dehazed.
Out  : models\\lantern_yolo.pt  (best weights) and dataset\\yolo\\ (generated, safe to delete)
"""
import argparse
import glob
import os
import shutil

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
DS = os.path.join(ROOT, "dataset")
OUT_DS = os.path.join(DS, "yolo")
CLASSES = ["Dumper", "Excavator", "Wheel loader", "Dozer/Grader", "Drill rig", "Light vehicle", "Person", "Obstacle"]


def frame_time(path):
    return float(os.path.splitext(os.path.basename(path))[0].split("_")[1])


def signature(path):
    return cv2.resize(cv2.imread(path, 0), (48, 27), interpolation=cv2.INTER_AREA).astype(np.float32)


def build_split(blocks, val_blocks, gap, dup_thr):
    reviewed = set(open(os.path.join(DS, "reviewed.txt")).read().split())
    train, val, skipped = [], [], []
    for tag in ("v1", "v2"):
        fs = sorted((f for f in glob.glob(os.path.join(DS, "frames_clean", tag, "*.jpg"))
                     if os.path.basename(f) in reviewed), key=frame_time)
        n = len(fs)
        edges = np.linspace(0, n, blocks + 1).astype(int)
        held = np.zeros(n, bool)
        for b in val_blocks:
            held[edges[b]:edges[b + 1]] = True
        near = np.zeros(n, bool)  # train frames within `gap` frames of a val frame are dropped
        for i in np.where(held)[0]:
            near[max(0, i - gap):i + gap + 1] = True
        for i, f in enumerate(fs):
            if held[i]:
                val.append(f)
            elif near[i]:
                skipped.append(f)
            else:
                train.append(f)
    val_sig = [signature(f) for f in val]
    v3_in = v3_dup = 0
    for f in sorted(glob.glob(os.path.join(DS, "frames_clean", "v3", "*.jpg"))):
        if os.path.basename(f) not in reviewed:
            continue
        s = signature(f)
        if val_sig and min(np.abs(s - v).mean() for v in val_sig) < dup_thr:
            v3_dup += 1
            continue
        train.append(f)
        v3_in += 1
    print(f"split: train {len(train)} frames ({v3_in} from v3, {v3_dup} v3 near-duplicates of val skipped), "
          f"val {len(val)}, gap-dropped {len(skipped)}")
    return train, val


def label_of(frame):
    tag = os.path.basename(os.path.dirname(frame))
    return os.path.join(DS, "labels", tag, os.path.splitext(os.path.basename(frame))[0] + ".txt")


def write_set(name, frames, dehazed_too=False, dehazed_only=False):
    img_dir = os.path.join(OUT_DS, "images", name)
    lab_dir = os.path.join(OUT_DS, "labels", name)
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lab_dir, exist_ok=True)
    for f in frames:
        stem = os.path.splitext(os.path.basename(f))[0]
        lab = label_of(f)
        variants = []
        if not dehazed_only:
            variants.append((f, stem))
        if dehazed_too or dehazed_only:
            variants.append((f.replace("frames_clean", "frames_dehazed"), stem + "_dh"))
        for src, nm in variants:
            shutil.copy(src, os.path.join(img_dir, nm + ".jpg"))
            if os.path.exists(lab):
                shutil.copy(lab, os.path.join(lab_dir, nm + ".txt"))
            else:
                open(os.path.join(lab_dir, nm + ".txt"), "w").close()


def write_yaml(name, train_set, val_set):
    path = os.path.join(OUT_DS, name + ".yaml")
    with open(path, "w") as fh:
        fh.write(f'path: "{OUT_DS.replace(os.sep, "/")}"\ntrain: images/{train_set}\nval: images/{val_set}\nnames:\n')
        fh.writelines(f"  {i}: {n}\n" for i, n in enumerate(CLASSES))
    return path


def class_counts(frames):
    c = np.zeros(len(CLASSES), int)
    for f in frames:
        if os.path.exists(label_of(f)):
            for line in open(label_of(f)):
                if line.strip():
                    c[int(line.split()[0])] += 1
    return c


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="yolo11s", help="yolo11n or yolo11s (weights expected in models\\)")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--blocks", type=int, default=10, help="time blocks per video")
    p.add_argument("--val-blocks", type=int, nargs="*", default=[2, 7], help="which blocks are held out")
    p.add_argument("--gap", type=int, default=3, help="frames dropped from train on each side of a val block")
    p.add_argument("--dup-thr", type=float, default=8.0, help="mean abs diff below which a v3 frame counts as a val duplicate")
    a = p.parse_args()

    train, val = build_split(a.blocks, a.val_blocks, a.gap, a.dup_thr)
    ct, cv = class_counts(train), class_counts(val)
    print(f"{'class':<14}{'train':>7}{'val':>6}")
    for n, x, y in zip(CLASSES, ct, cv):
        print(f"{n:<14}{x:>7}{y:>6}" + ("   <- no training examples" if x == 0 else "   <- no val examples" if y == 0 else ""))

    shutil.rmtree(OUT_DS, ignore_errors=True)
    write_set("train", train, dehazed_too=True)
    write_set("val_raw", val)
    write_set("val_dehazed", val, dehazed_only=True)
    y_raw = write_yaml("raw", "train", "val_raw")
    y_dh = write_yaml("dehazed", "train", "val_dehazed")

    from ultralytics import YOLO
    model = YOLO(os.path.join(ROOT, "models", a.model + ".pt"))
    model.train(data=y_raw, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=0, workers=a.workers, patience=30,
                cache="ram",
                project=os.path.join(ROOT, "runs"), name=f"lantern_{a.model}", exist_ok=True, plots=False,
                close_mosaic=10, degrees=0, flipud=0.0, verbose=False)
    best = os.path.join(ROOT, "runs", f"lantern_{a.model}", "weights", "best.pt")
    shutil.copy(best, os.path.join(ROOT, "models", "lantern_yolo.pt"))

    best_model = YOLO(best)
    for label, yml in (("RAW", y_raw), ("DEHAZED", y_dh)):
        m = best_model.val(data=yml, imgsz=a.imgsz, device=0, plots=False, verbose=False, workers=0)
        print(f"\n== held-out {label} frames: mAP50 {m.box.map50:.3f}  mAP50-95 {m.box.map:.3f}  "
              f"P {m.box.mp:.3f}  R {m.box.mr:.3f}")
        for i, ap in zip(m.box.ap_class_index, m.box.ap50):
            print(f"   {CLASSES[int(i)]:<14} AP50 {ap:.3f}")
    print("\nsaved models\\lantern_yolo.pt")


if __name__ == "__main__":
    main()
