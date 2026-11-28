"""Project LANTERN local simulation: stitching -> fog -> dehazing -> SSD detection.

Usage:
    python lantern_sim.py dehaze   [--images DIR] [--n N] [--beta B]
    python lantern_sim.py detect   [--images DIR] [--n N] [--beta B] [--model DIR]
    python lantern_sim.py stitch   [--image FILE]
    python lantern_sim.py classify [--images DIR] [--n N]
    python lantern_sim.py all
"""
import argparse
import glob
import os
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_IMAGES = os.path.join(ROOT, "cimfr", "images", "test")
DEFAULT_MODEL = os.path.join(ROOT, "models", "ssd_mobilenet_v2_320x320_coco17_tpu-8", "saved_model")
REPO_CLASSIFIER = os.path.join(ROOT, "cimfr", "Vehicle detection", "model.h5")
OUT = os.path.join(ROOT, "outputs")


# ---------------------------------------------------------------- fog model
def add_synthetic_fog(img, beta=2.5, airlight=(225, 225, 225)):
    """Koschmieder model Q = J*t + A*(1-t), t = exp(-beta*d); depth grows toward the horizon."""
    h, w = img.shape[:2]
    rows = np.linspace(1.0, 0.15, h, dtype=np.float32)[:, None]
    depth = np.repeat(rows, w, axis=1)
    t = np.exp(-beta * depth)[..., None]
    fog = img.astype(np.float32) * t + np.array(airlight, np.float32) * (1 - t)
    return np.clip(fog, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- enhancers
def clahe_baseline(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def clahe_v(img, clip=2.0, grid=8):
    h, s, v = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    v = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(v)
    return cv2.cvtColor(cv2.merge([h, s, v]), cv2.COLOR_HSV2BGR)


def simplest_color_balance(img, percent=10):
    """Vectorised version of cimfr/Enhancement/Enhance.simplest_cb."""
    half = percent / 200.0
    out = []
    for ch in cv2.split(img):
        lo, hi = np.quantile(ch, [half, 1 - half])
        ch = np.clip(ch, lo, hi).astype(np.float32)
        out.append(cv2.normalize(ch, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8))
    return cv2.merge(out)


def repo_enhance(img):
    """Exact algorithm shipped in cimfr/Enhancement (CLAHE on V + 10% colour balance)."""
    return simplest_color_balance(clahe_v(img), 10)


def dark_channel(img_f, patch=15):
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch, patch))
    return cv2.erode(np.min(img_f, axis=2), kernel)


def guided_filter(guide, src, r=40, eps=1e-3):
    mean = lambda x: cv2.boxFilter(x, cv2.CV_32F, (r, r))
    mi, ms = mean(guide), mean(src)
    a = (mean(guide * src) - mi * ms) / (mean(guide * guide) - mi * mi + eps)
    b = ms - a * mi
    return mean(a) * guide + mean(b)


def _dcp_core(img, omega=0.95, t0=0.1):
    f = img.astype(np.float32) / 255.0
    dc = dark_channel(f)
    n = max(int(dc.size * 0.001), 1)
    idx = np.argsort(dc.ravel())[-n:]
    A = f.reshape(-1, 3)[idx].max(axis=0)
    t = 1.0 - omega * dark_channel(f / np.maximum(A, 1e-3))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    t = np.clip(guided_filter(gray, t.astype(np.float32)), t0, 1.0)
    J = (f - A) / t[..., None] + A
    return np.clip(J * 255, 0, 255).astype(np.uint8), dc


def dcp(img):
    """He et al. Dark Channel Prior with guided-filter transmission refinement."""
    return _dcp_core(img)[0]


def sky_mask(img, dc):
    """Bright, low-texture regions connected to the top border are treated as sky."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    grad = cv2.blur(np.abs(cv2.Laplacian(gray, cv2.CV_32F)), (15, 15))
    cand = ((dc > 0.45) & (grad < 4.0)).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    n, labels = cv2.connectedComponents(cand)
    top = set(np.unique(labels[0])) - {0}
    mask = np.isin(labels, list(top)).astype(np.float32)
    return cv2.GaussianBlur(mask, (0, 0), 15)[..., None]


def cisacc(img):
    """Dual-zone CISACC: CLAHE-V on sky, DCP on ground, then colour correction + unsharp mask."""
    luma = clahe_v(img)
    ground, _ = _dcp_core(luma)
    m = sky_mask(img, dark_channel(img.astype(np.float32) / 255.0))
    sky = clahe_v(img, clip=1.0, grid=2)  # gentle, near-global: avoids amplifying cloud texture
    fused = (m * sky.astype(np.float32) + (1 - m) * ground.astype(np.float32)).astype(np.uint8)
    balanced = simplest_color_balance(fused, 2)
    blur = cv2.GaussianBlur(balanced, (0, 0), 2.0)
    return cv2.addWeighted(balanced, 1.5, blur, -0.5, 0)


def guide_cisacc_fixed(img):
    """The guide's Section 6 snippet with the transmission scaling bug fixed (/255)."""
    enhanced = clahe_v(img)
    dc = dark_channel(enhanced)
    A = float(np.percentile(dc, 99.9))
    norm = enhanced.astype(np.float32) / max(A, 1.0)
    t = 1.0 - 0.95 * dark_channel(np.clip(norm * 255, 0, 255).astype(np.uint8)).astype(np.float32) / 255.0
    t = np.clip(t, 0.1, 1.0)[..., None]
    J = np.clip((enhanced.astype(np.float32) - A) / t + A, 0, 255).astype(np.uint8)
    blur = cv2.GaussianBlur(J, (0, 0), 2.0)
    return cv2.addWeighted(J, 1.5, blur, -0.5, 0)


ENHANCERS = {
    "foggy_raw": lambda x: x,
    "clahe": clahe_baseline,
    "dcp": dcp,
    "repo_enhance": repo_enhance,
    "guide_snippet_fixed": guide_cisacc_fixed,
    "cisacc": cisacc,
}


# ---------------------------------------------------------------- metrics
def michelson_contrast(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lo, hi = np.percentile(g, [1, 99])
    return (hi - lo) / (hi + lo + 1e-6)


def psnr(a, b):
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def ssim(a, b):
    a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)
    b = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    g = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    ma, mb = g(a), g(b)
    va, vb, cov = g(a * a) - ma ** 2, g(b * b) - mb ** 2, g(a * b) - ma * mb
    s = ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2))
    return float(s.mean())


_SIFT = None


def sift_keypoints(img):
    global _SIFT
    _SIFT = _SIFT or cv2.SIFT_create()
    return len(_SIFT.detect(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None))


def load_images(folder, n):
    files = sorted(f for ext in ("*.jpg", "*.jpeg", "*.png") for f in glob.glob(os.path.join(folder, ext)))
    imgs = []
    for f in files[:n]:
        im = cv2.imread(f)
        if im is not None:
            imgs.append((os.path.basename(f), cv2.resize(im, (640, 480))))
    if not imgs:
        raise SystemExit(f"No images found in {folder}")
    return imgs


# ---------------------------------------------------------------- stages
def run_dehaze(images, n, beta):
    imgs = load_images(images, n)
    os.makedirs(OUT, exist_ok=True)
    rows = {k: [] for k in ENHANCERS}
    for i, (name, clean) in enumerate(imgs):
        foggy = add_synthetic_fog(clean, beta)
        tiles = [clean]
        for k, fn in ENHANCERS.items():
            t0 = time.perf_counter()
            out = fn(foggy)
            dt = time.perf_counter() - t0
            rows[k].append((michelson_contrast(out), out.mean(), sift_keypoints(out), dt, psnr(out, clean), ssim(out, clean)))
            tiles.append(out)
        if i < 3:
            labelled = [cv2.putText(t.copy(), lbl, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                        for t, lbl in zip(tiles, ["clean"] + list(ENHANCERS))]
            labelled += [np.zeros_like(clean)] * (-len(labelled) % 4)
            grid = np.vstack([np.hstack(labelled[i:i + 4]) for i in range(0, len(labelled), 4)])
            cv2.imwrite(os.path.join(OUT, f"dehaze_{os.path.splitext(name)[0]}.jpg"), cv2.resize(grid, None, fx=0.5, fy=0.5))

    print(f"\nDEHAZING BENCHMARK  ({len(imgs)} images, synthetic fog beta={beta}, 640x480, CPU)")
    print(f"{'method':<22}{'contrast':>9}{'meanColor':>10}{'SIFT kp':>9}{'ms/frame':>10}{'PSNR':>8}{'SSIM':>7}")
    for k, r in rows.items():
        a = np.array(r)
        print(f"{k:<22}{a[:,0].mean():>9.3f}{a[:,1].mean():>10.1f}{a[:,2].mean():>9.0f}"
              f"{a[:,3].mean()*1000:>10.1f}{a[:,4].mean():>8.2f}{a[:,5].mean():>7.3f}")
    print(f"Comparison grids written to {OUT}")


COCO_HAZARDS = {1: "person", 3: "car", 4: "motorcycle", 6: "bus", 8: "truck", 2: "bicycle"}


def _iou(a, b):
    y1, x1 = max(a[0], b[0]), max(a[1], b[1])
    y2, x2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, y2 - y1) * max(0, x2 - x1)
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return inter / (area(a) + area(b) - inter + 1e-9)


def run_detect(images, n, beta, model_dir, thr=0.4):
    import tensorflow as tf
    imgs = load_images(images, n)
    model = tf.saved_model.load(model_dir)

    def detect(img):
        t = tf.convert_to_tensor(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)[None], dtype=tf.uint8)
        d = model(t)
        keep = d["detection_scores"][0].numpy() >= thr
        return d["detection_boxes"][0].numpy()[keep], d["detection_classes"][0].numpy()[keep].astype(int), d["detection_scores"][0].numpy()[keep]

    detect(imgs[0][1])  # warm-up graph tracing
    methods = ["foggy_raw", "clahe", "dcp", "repo_enhance", "cisacc"]
    stats = {m: {"tp": 0, "n": 0, "ms": []} for m in methods}
    ref_total = 0
    os.makedirs(OUT, exist_ok=True)
    for i, (name, clean) in enumerate(imgs):
        ref_boxes, ref_cls, _ = detect(clean)
        ref_total += len(ref_boxes)
        foggy = add_synthetic_fog(clean, beta)
        for m in methods:
            t0 = time.perf_counter()
            frame = ENHANCERS[m](foggy)
            boxes, cls, scores = detect(frame)
            stats[m]["ms"].append((time.perf_counter() - t0) * 1000)
            stats[m]["n"] += len(boxes)
            used = set()
            for rb, rc in zip(ref_boxes, ref_cls):
                for j, (b, c) in enumerate(zip(boxes, cls)):
                    if j not in used and c == rc and _iou(rb, b) >= 0.5:
                        used.add(j)
                        stats[m]["tp"] += 1
                        break
            if i < 3 and m in ("foggy_raw", "cisacc"):
                vis = frame.copy()
                h, w = vis.shape[:2]
                for b, c, s in zip(boxes, cls, scores):
                    p1, p2 = (int(b[1] * w), int(b[0] * h)), (int(b[3] * w), int(b[2] * h))
                    cv2.rectangle(vis, p1, p2, (0, 255, 0), 2)
                    cv2.putText(vis, f"{COCO_HAZARDS.get(c, c)} {s:.2f}", (p1[0], max(p1[1] - 6, 14)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                cv2.imwrite(os.path.join(OUT, f"detect_{m}_{os.path.splitext(name)[0]}.jpg"), vis)

    print(f"\nDETECTION UNDER FOG  ({len(imgs)} images, beta={beta}, score>={thr}, COCO SSD-MobileNet v2)")
    print(f"Reference = detections on the clean image ({ref_total} boxes). Recall = matched (same class, IoU>=0.5).")
    print(f"{'pipeline':<16}{'recall':>8}{'boxes':>7}{'ms/frame (enh+det)':>20}{'FPS':>7}")
    for m, s in stats.items():
        rec = s["tp"] / ref_total if ref_total else float("nan")
        ms = np.mean(s["ms"])
        print(f"{m:<16}{rec:>8.2f}{s['n']:>7}{ms:>20.1f}{1000/ms:>7.1f}")


def stitch(frames):
    """SIFT + Brute-Force (ratio test) + RANSAC homography, chained left-to-right."""
    sift = cv2.SIFT_create()
    bf = cv2.BFMatcher(cv2.NORM_L2)
    pano = frames[0]
    for nxt in frames[1:]:
        k1, d1 = sift.detectAndCompute(cv2.cvtColor(pano, cv2.COLOR_BGR2GRAY), None)
        k2, d2 = sift.detectAndCompute(cv2.cvtColor(nxt, cv2.COLOR_BGR2GRAY), None)
        good = [m for m, n2 in bf.knnMatch(d2, d1, k=2) if m.distance < 0.75 * n2.distance]
        if len(good) < 10:
            raise RuntimeError(f"Not enough matches ({len(good)})")
        src = np.float32([k2[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([k1[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
        h1, w1 = pano.shape[:2]
        h2, w2 = nxt.shape[:2]
        corners = cv2.perspectiveTransform(np.float32([[0, 0], [w2, 0], [w2, h2], [0, h2]]).reshape(-1, 1, 2), H)
        width = int(max(w1, corners[:, 0, 0].max()))
        warped = cv2.warpPerspective(nxt, H, (width, h1))
        warped[:h1, :w1][pano.sum(axis=2) > 0] = pano[pano.sum(axis=2) > 0]
        pano = warped
    return pano


def run_stitch(image):
    """Simulate three overlapping front cameras by cropping one wide frame, then re-stitch it."""
    src = cv2.imread(image)
    src = cv2.resize(src, (1200, 400))
    w = src.shape[1]
    cams = [src[:, 0:480], src[:, 360:840], src[:, 720:1200]]  # 25% overlap
    os.makedirs(OUT, exist_ok=True)
    t0 = time.perf_counter()
    pano = stitch(cams)
    dt = (time.perf_counter() - t0) * 1000
    crop = pano[:, :w]
    err = np.abs(crop.astype(np.int16) - src[:, :crop.shape[1]].astype(np.int16)).mean()
    cv2.imwrite(os.path.join(OUT, "stitch_cameras.jpg"), np.hstack(cams))
    cv2.imwrite(os.path.join(OUT, "stitch_panorama.jpg"), pano)
    print(f"\nSTITCHING  3 cams of 480px (25% overlap) -> panorama {pano.shape[1]}x{pano.shape[0]} "
          f"in {dt:.0f} ms, mean abs error vs source = {err:.2f} gray levels")


def run_classify(images, n):
    """Run the repo's 7-class Keras CNN (48x48 grayscale, channels_first) rebuilt as channels_last."""
    import h5py
    import tensorflow as tf
    L = tf.keras.layers
    model = tf.keras.Sequential([
        L.Input((48, 48, 1)),
        L.Conv2D(64, 3, activation="relu"), L.Activation("relu"), L.MaxPooling2D(2),
        L.Conv2D(64, 3), L.Activation("relu"), L.MaxPooling2D(2),
        L.Permute((3, 1, 2)), L.Flatten(),  # reproduce channels_first flatten order
        L.Dense(58, activation="relu"), L.Dense(7, activation="softmax"),
    ])
    with h5py.File(REPO_CLASSIFIER, "r") as f:
        g = f["model_weights"] if "model_weights" in f else f
        w = lambda layer: [g[layer][layer][k][()] for k in ("kernel:0", "bias:0")]
        dense_layers = [l for l in model.layers if isinstance(l, (L.Conv2D, L.Dense))]
        for layer, name in zip(dense_layers, ["conv2d_1", "conv2d_2", "dense_1", "dense_2"]):
            layer.set_weights(w(name))
    names = ["Dragline", "drill_machine", "Dumper", "excavator", "grader", "jeep", "loader"]
    imgs = load_images(images, n)
    batch = np.stack([cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (48, 48)) for _, im in imgs])[..., None] / 255.0
    preds = model.predict(batch.astype(np.float32), verbose=0).argmax(1)
    print(f"\nREPO 7-CLASS CLASSIFIER on {len(imgs)} images from {images}")
    for c in range(7):
        print(f"  {names[c]:<14}{int((preds == c).sum()):>4}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["dehaze", "detect", "stitch", "classify", "all"])
    p.add_argument("--images", default=DEFAULT_IMAGES)
    p.add_argument("--image", default=None)
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--beta", type=float, default=2.5)
    p.add_argument("--model", default=DEFAULT_MODEL)
    a = p.parse_args()
    first = load_images(a.images, 1)[0][0]
    if a.stage in ("stitch", "all"):
        run_stitch(a.image or os.path.join(a.images, first))
    if a.stage in ("dehaze", "all"):
        run_dehaze(a.images, a.n, a.beta)
    if a.stage in ("detect", "all"):
        run_detect(a.images, a.n, a.beta, a.model)
    if a.stage in ("classify", "all"):
        run_classify(a.images, a.n)


if __name__ == "__main__":
    main()
