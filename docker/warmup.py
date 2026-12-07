"""Build-time warm-up: run stages 1-4 once with the default options on a drawn figure, so
whatever models the defaults use (background, pose, parts...) are downloaded into the image.

It reads no model names itself: when the pipeline's defaults change, the image follows.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def figure() -> np.ndarray:
    img = np.full((720, 480, 3), 255, np.uint8)
    ink, skin, shirt, pants = (30, 30, 30), (150, 190, 240), (200, 120, 40), (90, 60, 50)
    for sgn in (-1, 1):
        leg = np.array([(240 + sgn * 60, 400), (240 + sgn * 90, 660), (240 + sgn * 40, 660), (240, 460)])
        cv2.fillPoly(img, [leg], pants)
        arm = np.array([(240 + sgn * 90, 200), (240 + sgn * 190, 340), (240 + sgn * 160, 360), (240 + sgn * 80, 260)])
        cv2.fillPoly(img, [arm], shirt)
    cv2.fillPoly(img, [np.array([(150, 190), (330, 190), (310, 420), (170, 420)])], shirt)
    cv2.circle(img, (240, 120), 76, skin, -1)
    cv2.circle(img, (240, 120), 76, ink, 4)
    return img


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "warmup.png"
        cv2.imwrite(str(src), figure())
        cmd = [sys.executable, str(ROOT / "main.py"), str(src), "--style", "both", "--json-only",
               "--json", str(Path(tmp) / "warmup.json")]
        return subprocess.call(cmd, cwd=tmp)


if __name__ == "__main__":
    sys.exit(main())
