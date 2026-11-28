"""Drop images into .\\input and classify them with the repo's pretrained 7-class mining model.

The pretrained model in cimfr\\Vehicle detection (model.h5) is a 48x48 grayscale CNN *classifier*:
it labels the whole image as one of 7 classes. It does not output bounding boxes.

Usage:
    .\\.venv\\Scripts\\python.exe lantern_classify.py                 # every image in .\\input
    .\\.venv\\Scripts\\python.exe lantern_classify.py photo.jpg       # a single file
    .\\.venv\\Scripts\\python.exe lantern_classify.py --dehaze cisacc # dehaze before classifying
"""
import argparse
import glob
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2
import numpy as np

import lantern_sim as sim

CLASSES = ["Dragline", "Drill machine", "Dumper/Haul truck", "Excavator", "Grader", "Jeep", "Loader"]
INPUT = os.path.join(sim.ROOT, "input")


def build_model():
    import h5py
    import tensorflow as tf
    L = tf.keras.layers
    model = tf.keras.Sequential([
        L.Input((48, 48, 1)),
        L.Conv2D(64, 3, activation="relu"), L.Activation("relu"), L.MaxPooling2D(2),
        L.Conv2D(64, 3), L.Activation("relu"), L.MaxPooling2D(2),
        L.Permute((3, 1, 2)), L.Flatten(),  # original model was channels_first
        L.Dense(58, activation="relu"), L.Dense(7, activation="softmax"),
    ])
    with h5py.File(sim.REPO_CLASSIFIER, "r") as f:
        g = f["model_weights"] if "model_weights" in f else f
        layers = [l for l in model.layers if isinstance(l, (L.Conv2D, L.Dense))]
        for layer, name in zip(layers, ["conv2d_1", "conv2d_2", "dense_1", "dense_2"]):
            layer.set_weights([g[name][name][k][()] for k in ("kernel:0", "bias:0")])
    return model


def preprocess(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return (cv2.resize(gray, (48, 48)).astype(np.float32) / 255.0)[None, ..., None]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("images", nargs="*", help="image files (default: every image in .\\input)")
    p.add_argument("--dehaze", default="none", choices=["none"] + [k for k in sim.ENHANCERS if k != "foggy_raw"])
    p.add_argument("--out", default=sim.OUT)
    a = p.parse_args()

    files = a.images
    if not files:
        os.makedirs(INPUT, exist_ok=True)
        files = sorted(f for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")
                       for f in glob.glob(os.path.join(INPUT, ext)))
    if not files:
        raise SystemExit(f"No images found. Put photos in {INPUT} or pass file paths.")

    model = build_model()
    os.makedirs(a.out, exist_ok=True)
    for f in files:
        img = cv2.imread(f)
        if img is None:
            print(f"\n{f}: unreadable, skipped")
            continue
        if img.shape[1] > 1280:
            img = cv2.resize(img, None, fx=1280 / img.shape[1], fy=1280 / img.shape[1], interpolation=cv2.INTER_AREA)
        shown = img if a.dehaze == "none" else sim.ENHANCERS[a.dehaze](img)
        probs = model.predict(preprocess(shown), verbose=0)[0]
        top = np.argsort(-probs)[:3]
        print(f"\n{os.path.basename(f)}  (dehaze={a.dehaze})")
        for rank, i in enumerate(top):
            print(f"  {'>>' if rank == 0 else '  '} {CLASSES[i]:<18}{probs[i] * 100:6.1f}%")

        vis = shown.copy()
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 34), (0, 0, 0), -1)
        cv2.putText(vis, f"{CLASSES[top[0]]}  {probs[top[0]] * 100:.0f}%", (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        out = os.path.join(a.out, f"{os.path.splitext(os.path.basename(f))[0]}_classified.jpg")
        cv2.imwrite(out, vis)
        print(f"  saved {out}")


if __name__ == "__main__":
    main()
