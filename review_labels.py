"""Fast box reviewer: draft boxes are pre-loaded, you fix classes / delete / draw missing boxes.

    .\\.venv\\Scripts\\python.exe review_labels.py                # all videos, resumes where you left off
    .\\.venv\\Scripts\\python.exe review_labels.py --tag v1

Mouse   left-drag: draw a new box with the current class | left-click a box: select it
Keys    0-7   set current class (7 = Obstacle: rock, barrier, pole, parked kit, anything else in the way);
              also re-labels the selected box
        x / Del  delete selected box        Tab  select next box        f  set ALL boxes in the frame to current class
        c  clear all boxes (frame has no target)      z  undo last change in this frame
        n / Space / Right  save + next      b / Left  save + previous      q / Esc  save + quit
        d  drop the whole frame (moved to dataset\\rejected, never trained on)      u  restore the last dropped frame
        v  toggle raw <-> dehazed view (run make_dehazed.py first); the same boxes apply to both
Saved to dataset\\labels\\<tag>\\<frame>.txt (YOLO format). A frame counts as reviewed once you leave it with n/b.
"""
import argparse
import glob
import os
import shutil

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
DS = os.path.join(ROOT, "dataset")
CLASSES = ["Dumper", "Excavator", "Wheel loader", "Dozer/Grader", "Drill rig", "Light vehicle", "Person", "Obstacle"]
COLORS = [(0, 165, 255), (0, 200, 0), (255, 128, 0), (200, 0, 200), (0, 0, 255), (255, 255, 0), (180, 60, 120), (0, 255, 255)]
LEFT, RIGHT = 2424832, 2555904  # cv2.waitKeyEx arrow codes on Windows


def read_labels(path):
    out = []
    if os.path.exists(path):
        for line in open(path):
            p = line.split()
            if len(p) == 5:
                c, cx, cy, w, h = int(p[0]), *map(float, p[1:])
                out.append([c, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
    return out


def write_labels(path, boxes):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        for c, x0, y0, x1, y1 in boxes:
            fh.write(f"{c} {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f}\n")


def lab_path(f):
    return os.path.join(DS, "labels", os.path.basename(os.path.dirname(f)), os.path.splitext(os.path.basename(f))[0] + ".txt")


def reject_frame(f):
    """Move a frame (and its saved label, if any) to dataset\\rejected so training never sees it. Returns restore info."""
    tag = os.path.basename(os.path.dirname(f))
    dst_dir = os.path.join(DS, "rejected", tag)
    os.makedirs(dst_dir, exist_ok=True)
    moved = []
    for src in (f, lab_path(f)):
        if os.path.exists(src):
            dst = os.path.join(dst_dir, os.path.basename(src))
            shutil.move(src, dst)
            moved.append((dst, src))
    return moved


def restore_frame(moved):
    for dst, src in moved:
        os.makedirs(os.path.dirname(src), exist_ok=True)
        shutil.move(dst, src)


class Frame:
    """Editing state for one frame (pure logic, no GUI, so it can be tested)."""

    def __init__(self, boxes):
        self.boxes = [list(b) for b in boxes]
        self.sel = -1
        self.cur_class = 0
        self.history = []

    def _push(self):
        self.history.append([list(b) for b in self.boxes])

    def set_class(self, c):
        self.cur_class = c
        if 0 <= self.sel < len(self.boxes):
            self._push()
            self.boxes[self.sel][0] = c

    def delete(self):
        if 0 <= self.sel < len(self.boxes):
            self._push()
            del self.boxes[self.sel]
            self.sel = -1

    def next_sel(self):
        if self.boxes:
            self.sel = (self.sel + 1) % len(self.boxes)

    def fill(self):
        self._push()
        for b in self.boxes:
            b[0] = self.cur_class

    def clear(self):
        self._push()
        self.boxes, self.sel = [], -1

    def undo(self):
        if self.history:
            self.boxes = self.history.pop()
            self.sel = -1

    def add(self, x0, y0, x1, y1):
        x0, x1 = sorted((min(max(x0, 0), 1), min(max(x1, 0), 1)))
        y0, y1 = sorted((min(max(y0, 0), 1), min(max(y1, 0), 1)))
        if (x1 - x0) < 0.005 or (y1 - y0) < 0.005:
            return False
        self._push()
        self.boxes.append([self.cur_class, x0, y0, x1, y1])
        self.sel = len(self.boxes) - 1
        return True

    def pick(self, x, y):
        """Select the smallest box containing the point."""
        hits = [(i, (b[3] - b[1]) * (b[4] - b[2])) for i, b in enumerate(self.boxes) if b[1] <= x <= b[3] and b[2] <= y <= b[4]]
        self.sel = min(hits, key=lambda t: t[1])[0] if hits else -1


def text_color(bgr):
    """Black text on light box colours (yellow, cyan, ...), white on dark ones."""
    b, g, r = bgr
    return (0, 0, 0) if 0.114 * b + 0.587 * g + 0.299 * r > 130 else (255, 255, 255)


def render(img, fr, title, scale, drag=None):
    vis = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    H, W = vis.shape[:2]
    for i, (c, x0, y0, x1, y1) in enumerate(fr.boxes):
        p1, p2 = (int(x0 * W), int(y0 * H)), (int(x1 * W), int(y1 * H))
        thick = 4 if i == fr.sel else 2
        cv2.rectangle(vis, p1, p2, COLORS[c], thick)
        label = CLASSES[c] + ("  [selected]" if i == fr.sel else "")
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(vis, (p1[0], p1[1] - th - 8), (p1[0] + tw + 6, p1[1]), COLORS[c], -1)
        cv2.putText(vis, label, (p1[0] + 3, p1[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, text_color(COLORS[c]), 2, cv2.LINE_AA)
    if drag:
        cv2.rectangle(vis, drag[0], drag[1], COLORS[fr.cur_class], 1)
    bar = np.full((60, W, 3), 25, np.uint8)
    cv2.putText(bar, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    x = 8
    for i, n in enumerate(CLASSES):
        t = f"{i}={n}"
        cv2.putText(bar, t, (x, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[i], 2 if i == fr.cur_class else 1, cv2.LINE_AA)
        x += cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0] + 14
    cv2.putText(bar, f"drawing as: {CLASSES[fr.cur_class]}", (W - 230, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                COLORS[fr.cur_class], 2, cv2.LINE_AA)
    return np.vstack([vis, bar])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", default=None)
    p.add_argument("--view", default="raw", choices=["raw", "dehazed"], help="which copy to show first (toggle with v)")
    p.add_argument("--scale", type=float, default=0.9)
    a = p.parse_args()

    pattern = os.path.join(DS, "frames_clean", a.tag or "v*", "*.jpg")
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"No frames match {pattern}. Run prepare_frames.py first.")
    done_file = os.path.join(DS, "reviewed.txt")
    done = set(open(done_file).read().split()) if os.path.exists(done_file) else set()
    idx = next((i for i, f in enumerate(files) if os.path.basename(f) not in done), 0)

    state = {"fr": None, "drag": None, "start": None, "img": None, "dehazed": a.view == "dehazed"}
    rejected = []

    def frame_image(f):
        """Raw or dehazed copy of the same frame (same pixels' positions, so boxes are valid on both)."""
        if state["dehazed"]:
            alt = f.replace("frames_clean", "frames_dehazed")
            if os.path.exists(alt):
                return cv2.imread(alt)
        return cv2.imread(f)

    def paths(f):
        tag = os.path.basename(os.path.dirname(f))
        stem = os.path.splitext(os.path.basename(f))[0]
        return os.path.join(DS, "labels", tag, stem + ".txt"), os.path.join(DS, "labels_draft", tag, stem + ".txt")

    def load(i):
        lab, draft = paths(files[i])
        state["fr"] = Frame(read_labels(lab if os.path.exists(lab) else draft))
        state["img"] = frame_image(files[i])

    def save(i, mark=True):
        write_labels(paths(files[i])[0], state["fr"].boxes)
        if mark:
            done.add(os.path.basename(files[i]))
            open(done_file, "w").write("\n".join(sorted(done)) + "\n")

    def on_mouse(ev, x, y, flags, _):
        fr, img = state["fr"], state["img"]
        W, H = img.shape[1] * a.scale, img.shape[0] * a.scale
        if y >= H:  # status bar
            return
        if ev == cv2.EVENT_LBUTTONDOWN:
            state["start"] = (x, y)
        elif ev == cv2.EVENT_MOUSEMOVE and state["start"]:
            state["drag"] = (state["start"], (x, y))
        elif ev == cv2.EVENT_LBUTTONUP and state["start"]:
            sx, sy = state["start"]
            state["start"], state["drag"] = None, None
            if abs(x - sx) < 6 and abs(y - sy) < 6:
                fr.pick(x / W, y / H)
            else:
                fr.add(sx / W, sy / H, x / W, y / H)

    cv2.namedWindow("review", cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback("review", on_mouse)
    load(idx)
    while True:
        title = (f"{idx + 1}/{len(files)}  {os.path.basename(files[idx])}  [{'DEHAZED' if state['dehazed'] else 'RAW'}]  "
                 f"reviewed: {len(done)}  | n=next b=back v=raw/dehazed d=drop frame u=undo drop x=del box q=quit")
        cv2.imshow("review", render(state["img"], state["fr"], title, a.scale, state["drag"]))
        k = cv2.waitKeyEx(30)
        if k == -1:
            continue
        fr = state["fr"]
        if ord("0") <= k <= ord("7"):
            fr.set_class(k - ord("0"))
        elif k in (ord("x"), 3014656):
            fr.delete()
        elif k == 9:
            fr.next_sel()
        elif k == ord("f"):
            fr.fill()
        elif k == ord("c"):
            fr.clear()
        elif k == ord("z"):
            fr.undo()
        elif k == ord("v"):  # toggle raw <-> dehazed view; boxes stay where they are
            state["dehazed"] = not state["dehazed"]
            state["img"] = frame_image(files[idx])
        elif k == ord("d"):  # reject the whole frame (kept in dataset\rejected, reversible with u)
            rejected.append((files[idx], reject_frame(files[idx])))
            files.pop(idx)
            if not files:
                break
            idx = min(idx, len(files) - 1)
            load(idx)
        elif k == ord("u") and rejected:  # restore the last rejected frame
            orig, moved = rejected.pop()
            restore_frame(moved)
            files.append(orig)
            files.sort()
            idx = files.index(orig)
            load(idx)
        elif k in (ord("n"), ord(" "), RIGHT):
            save(idx)
            if idx + 1 >= len(files):
                break
            idx += 1
            load(idx)
        elif k in (ord("b"), LEFT):
            save(idx)
            idx = max(0, idx - 1)
            load(idx)
        elif k in (ord("q"), 27):
            save(idx, mark=False)
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
