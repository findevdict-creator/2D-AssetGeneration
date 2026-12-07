import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def draw_character(size=(360, 240)) -> np.ndarray:
    """A flat cartoon figure on a white background (BGR), no model needed."""
    h, w = size
    img = np.full((h, w, 3), 255, np.uint8)
    ink = (30, 30, 30)
    skin, shirt, pants = (150, 190, 240), (200, 120, 40), (90, 60, 50)
    cx = w // 2
    for color, pts in [
        (pants, [(cx - 30, 200), (cx - 45, 330), (cx - 20, 330), (cx, 230)]),
        (pants, [(cx + 30, 200), (cx + 45, 330), (cx + 20, 330), (cx, 230)]),
    ]:
        cv2.fillPoly(img, [np.array(pts)], color)
        cv2.polylines(img, [np.array(pts)], True, ink, 3)
    torso = np.array([(cx - 45, 95), (cx + 45, 95), (cx + 35, 210), (cx - 35, 210)])
    cv2.fillPoly(img, [torso], shirt)
    cv2.polylines(img, [torso], True, ink, 3)
    for sgn in (-1, 1):
        arm = np.array([(cx + sgn * 45, 100), (cx + sgn * 95, 170), (cx + sgn * 80, 180), (cx + sgn * 40, 130)])
        cv2.fillPoly(img, [arm], shirt)
        cv2.polylines(img, [arm], True, ink, 3)
    cv2.circle(img, (cx, 60), 38, skin, -1)
    cv2.circle(img, (cx, 60), 38, ink, 3)
    for sgn in (-1, 1):
        cv2.circle(img, (cx + sgn * 14, 52), 5, ink, -1)
    cv2.ellipse(img, (cx, 72), (14, 8), 0, 10, 170, ink, 3)
    return img


@pytest.fixture
def character_png(tmp_path):
    path = tmp_path / "character.png"
    cv2.imwrite(str(path), draw_character())
    return path
