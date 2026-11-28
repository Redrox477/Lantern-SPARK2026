"""Make dehazed (CISACC) copies of the cleaned frames, same names, so labels transfer 1:1.

    .\\.venv\\Scripts\\python.exe make_dehazed.py [--method cisacc]

dehaze keeps every pixel in place, so a box drawn on a raw frame is valid on its dehazed copy.
Reads dataset\\frames_clean\\<tag>\\*.jpg  ->  writes dataset\\frames_dehazed\\<tag>\\*.jpg
"""
import argparse
import glob
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2

import lantern_sim as sim

DS = os.path.join(sim.ROOT, "dataset")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", default="cisacc", choices=[k for k in sim.ENHANCERS if k != "foggy_raw"])
    a = p.parse_args()
    files = sorted(glob.glob(os.path.join(DS, "frames_clean", "v*", "*.jpg")))
    done = 0
    for f in files:
        tag = os.path.basename(os.path.dirname(f))
        out = os.path.join(DS, "frames_dehazed", tag, os.path.basename(f))
        if os.path.exists(out):
            continue
        os.makedirs(os.path.dirname(out), exist_ok=True)
        cv2.imwrite(out, sim.ENHANCERS[a.method](cv2.imread(f)), [cv2.IMWRITE_JPEG_QUALITY, 95])
        done += 1
    print(f"dehazed {done} new frames ({len(files)} total) with {a.method}")


if __name__ == "__main__":
    main()
