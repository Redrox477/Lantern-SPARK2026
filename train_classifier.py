"""Train a 8-way crop classifier (7 Kaggle mining-vehicle classes + background) with haze/blur augmentation.

The Kaggle '8class_obj_detection' set is 48x48 single-object thumbnails (no boxes), so it can only train a
classifier. lantern_detect.py uses SSD-MobileNet for the boxes and this model to name each box.

    .\\.venv\\Scripts\\python.exe train_classifier.py [--data PATH] [--epochs 25]
"""
import argparse
import glob
import os
import random

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = r"C:\Users\am36\Downloads\archive\8class_obj_detection\vehicle_dataset"
CLASS_DIRS = ["Dragline", "drill_machine", "Dumper", "excavator", "grader", "jeep", "loader"]
CLASSES = ["Dragline", "Drill machine", "Dumper/Haul truck", "Excavator", "Grader", "Jeep", "Loader", "background"]
BG = 7
SIZE = 64
OUT = os.path.join(ROOT, "models", "vehicle_cls.keras")


def imread(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def group_key(path):
    """_flip copies must stay in the same split as their original or validation is leaked."""
    stem = os.path.splitext(os.path.basename(path))[0].lower().replace("_flip", "")
    return os.path.basename(os.path.dirname(path)) + "/" + stem


def load_dataset(data):
    items = []
    for ci, d in enumerate(CLASS_DIRS):
        for f in glob.glob(os.path.join(data, d, "*")):
            img = imread(f)
            if img is not None:
                items.append((group_key(f), ci, cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)))
    return items


def cimfr_negatives(n):
    """Hard negatives: random crops from the labelled cimfr photos that don't touch any annotated machine box
    (poles, fences, buildings, ground, sky) at box-like scales and aspect ratios, including tall thin ones."""
    import xml.etree.ElementTree as ET
    rng = random.Random(1)
    items = []
    for xml in glob.glob(os.path.join(ROOT, "cimfr", "images", "*", "*.xml")):
        stem = os.path.splitext(xml)[0]
        img_path = next((stem + e for e in (".jpg", ".jpeg", ".png") if os.path.exists(stem + e)), None)
        if img_path is None:
            continue
        boxes = []
        for o in ET.parse(xml).getroot().iter("bndbox"):
            boxes.append([float(o.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")])
        items.append((img_path, boxes))
    out = []
    per_img = max(1, n // max(1, len(items)) + 1)
    for path, boxes in items:
        img = imread(path)
        if img is None:
            continue
        h, w = img.shape[:2]
        if any((b[2] - b[0]) * (b[3] - b[1]) > 0.7 * h * w for b in boxes):
            continue  # close-ups: almost no vehicle-free area
        for _ in range(per_img * 4):
            if len(out) >= n or sum(1 for o in out if o[1] == path) >= per_img:
                break
            ch = int(rng.uniform(0.1, 0.5) * min(h, w))
            cw = int(ch * np.exp(rng.uniform(np.log(0.25), np.log(3.0))))  # tall/thin ... wide
            if cw < 12 or ch < 12 or cw >= w or ch >= h:
                continue
            x, y = rng.randint(0, w - cw), rng.randint(0, h - ch)
            if any(min(x + cw, b[2]) > max(x, b[0]) and min(y + ch, b[3]) > max(y, b[1]) for b in boxes):
                continue
            out.append((cv2.resize(img[y:y + ch, x:x + cw], (SIZE, SIZE), interpolation=cv2.INTER_AREA), path))
    return [o[0] for o in out]


def synthetic_structures(n, backgrounds):
    """Poles, posts, lamp-posts, fences and striped barriers drawn on mud/sky/fog backgrounds: things that look
    like a thin mast to a thumbnail classifier but are not machines."""
    rng = random.Random(2)
    out = []
    for _ in range(n):
        bg = backgrounds[rng.randrange(len(backgrounds))].copy()
        s = SIZE
        shade = rng.choice([(30, 30, 30), (70, 70, 75), (120, 120, 120), (200, 200, 200), (40, 60, 90)])
        kind = rng.choice(["pole", "pole", "post_barrier", "fence", "stripes", "lamp"])
        if kind in ("pole", "post_barrier", "lamp"):
            x = rng.randint(int(.2 * s), int(.8 * s))
            wd = rng.randint(1, max(2, int(.08 * s)))
            top, bot = rng.randint(0, int(.25 * s)), rng.randint(int(.75 * s), s)
            cv2.rectangle(bg, (x, top), (x + wd, bot), shade, -1)
            if kind == "lamp":
                cv2.rectangle(bg, (x - rng.randint(3, 12), top), (x + wd + rng.randint(3, 12), top + 3), shade, -1)
            if kind == "post_barrier":
                y0 = rng.randint(int(.5 * s), int(.8 * s))
                for k in range(0, s, 8):  # white/dark striped barrier board
                    cv2.rectangle(bg, (k, y0), (k + 4, y0 + rng.randint(6, 14)), (235, 235, 235), -1)
                    cv2.rectangle(bg, (k + 4, y0), (k + 8, y0 + 10), shade, -1)
        elif kind == "fence":
            for k in range(rng.randint(2, 6)):
                x = rng.randint(0, s - 3)
                cv2.line(bg, (x, rng.randint(0, 10)), (x, s - rng.randint(0, 10)), shade, 1)
            cv2.line(bg, (0, rng.randint(10, s - 10)), (s, rng.randint(10, s - 10)), shade, 1)
        else:
            for k in range(0, s, rng.choice([6, 8, 10])):
                cv2.rectangle(bg, (k, 0), (k + 3, s), shade, -1)
        out.append(cv2.GaussianBlur(bg, (3, 3), rng.uniform(0, 1.2)))
    return out


def background_patches(n):
    """Mud / sky / fog patches from the project's sample photos, synthetic flat patches, cimfr hard negatives and
    synthetic poles/fences/barriers."""
    out = []
    files = glob.glob(os.path.join(ROOT, "samples", "*.jpg"))  # input\ is volatile test data: never train on it
    rng = random.Random(0)
    for f in files:
        img = imread(f)
        if img is None:
            continue
        h, w = img.shape[:2]
        # lower 45% of the frame is ground, top 12% sky; vehicles sit in between
        for region in ((0.58, 1.0), (0.0, 0.12)):
            y_lo, y_hi = int(region[0] * h), int(region[1] * h)
            for _ in range(n // max(1, 2 * len(files)) + 1):
                s = rng.randint(max(24, h // 12), max(40, h // 3))
                if y_hi - y_lo < s:
                    continue
                y = rng.randint(y_lo, y_hi - s)
                x = rng.randint(0, w - s)
                out.append(cv2.resize(img[y:y + s, x:x + s], (SIZE, SIZE), interpolation=cv2.INTER_AREA))
    for _ in range(n // 4):
        base = np.random.randint(0, 256, 3)
        p = np.clip(base + np.random.randn(SIZE, SIZE, 3) * np.random.uniform(2, 30), 0, 255).astype(np.uint8)
        out.append(cv2.GaussianBlur(p, (5, 5), 0))
    out += cimfr_negatives(2 * n)
    out += synthetic_structures(2 * n, out[:max(1, len(out))])
    return out


def augment(img):
    img = img.astype(np.float32)
    if random.random() < 0.5:
        img = img[:, ::-1]
    # random zoom/shift so the net sees loose and tight SSD boxes
    s = random.uniform(0.75, 1.0)
    cs = int(SIZE * s)
    y, x = random.randint(0, SIZE - cs), random.randint(0, SIZE - cs)
    img = cv2.resize(np.ascontiguousarray(img[y:y + cs, x:x + cs]), (SIZE, SIZE))
    if random.random() < 0.5:  # synthetic fog: I*t + A*(1-t)
        t = random.uniform(0.35, 0.9)
        a = random.uniform(150, 235)
        img = img * t + a * (1 - t)
    if random.random() < 0.4:
        k = random.choice([3, 5])
        img = cv2.GaussianBlur(img, (k, k), 0)
    if random.random() < 0.3:  # dehazed output is a bit grainy/over-contrasted
        img = img + np.random.randn(*img.shape) * random.uniform(2, 10)
    img = img * random.uniform(0.7, 1.3) + random.uniform(-25, 25)
    if random.random() < 0.3:  # grayscale: the original model was grayscale
        img = np.repeat(cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)[..., None], 3, 2)
    return np.clip(img, 0, 255).astype(np.float32)


def build():
    import tensorflow as tf
    L = tf.keras.layers
    inp = L.Input((SIZE, SIZE, 3))
    x = L.Rescaling(1 / 127.5, offset=-1)(inp)
    for f in (32, 64, 128, 192):
        x = L.Conv2D(f, 3, padding="same", use_bias=False)(x)
        x = L.BatchNormalization()(x)
        x = L.ReLU()(x)
        x = L.Conv2D(f, 3, padding="same", use_bias=False)(x)
        x = L.BatchNormalization()(x)
        x = L.ReLU()(x)
        x = L.MaxPooling2D(2)(x)
    x = L.GlobalAveragePooling2D()(x)
    x = L.Dropout(0.4)(x)
    out = L.Dense(len(CLASSES), activation="softmax")(x)
    return tf.keras.Model(inp, out)


def main():
    import tensorflow as tf
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=DATA)
    p.add_argument("--epochs", type=int, default=25)
    a = p.parse_args()

    random.seed(0), np.random.seed(0), tf.random.set_seed(0)
    items = load_dataset(a.data)
    print(f"{len(items)} labelled thumbnails")
    groups = sorted({g for g, _, _ in items})
    random.shuffle(groups)
    val_groups = set(groups[:int(0.15 * len(groups))])
    train = [(im, c) for g, c, im in items if g not in val_groups]
    val = [(im, c) for g, c, im in items if g in val_groups]
    bg = background_patches(400)
    random.shuffle(bg)
    train += [(im, BG) for im in bg[:int(len(bg) * .85)]]
    val += [(im, BG) for im in bg[int(len(bg) * .85):]]
    print(f"train {len(train)}  val {len(val)}  (background patches: {len(bg)})")

    def gen(data, aug):
        def g():
            idx = list(range(len(data)))
            while True:
                random.shuffle(idx)
                for i in idx:
                    im, c = data[i]
                    im = augment(im) if aug else im.astype(np.float32)
                    yield cv2.cvtColor(im, cv2.COLOR_BGR2RGB), c
                if not aug:
                    return
        return g

    sig = (tf.TensorSpec((SIZE, SIZE, 3), tf.float32), tf.TensorSpec((), tf.int32))
    bs = 64
    ds_tr = tf.data.Dataset.from_generator(gen(train, True), output_signature=sig).batch(bs).prefetch(2)
    ds_va = tf.data.Dataset.from_generator(gen(val, False), output_signature=sig).batch(bs)
    steps = len(train) // bs

    model = build()
    cb = [tf.keras.callbacks.ModelCheckpoint(OUT, monitor="val_accuracy", save_best_only=True),
          tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=8, restore_best_weights=True)]
    lr = tf.keras.optimizers.schedules.CosineDecay(2e-3, a.epochs * steps)
    model.compile(tf.keras.optimizers.Adam(lr), "sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(ds_tr, steps_per_epoch=steps, epochs=a.epochs, validation_data=ds_va, callbacks=cb, verbose=2)

    model = tf.keras.models.load_model(OUT)
    y_true, y_pred = [], []
    for xb, yb in ds_va:
        y_pred += list(np.argmax(model.predict(xb, verbose=0), 1))
        y_true += list(yb.numpy())
    cm = np.zeros((8, 8), int)
    for t, q in zip(y_true, y_pred):
        cm[t, q] += 1
    print("\nHeld-out confusion matrix (rows=true, cols=pred):\n", cm)
    print("held-out accuracy:", np.trace(cm) / cm.sum())
    print("saved", OUT)


if __name__ == "__main__":
    main()
