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


def draw_landscape(size=(270, 480)) -> np.ndarray:
    """Sky, far mountains, green ground and a near tree (BGR): a scene with clear depth bands."""
    h, w = size
    img = np.zeros((h, w, 3), np.uint8)
    for y in range(h):
        t = y / h
        img[y] = (235 - 40 * t, 200 - 30 * t, 150 - 40 * t)  # sky gradient
    mountains = np.array([(0, 150), (90, 70), (170, 130), (260, 60), (380, 140), (480, 90), (480, 170), (0, 170)])
    cv2.fillPoly(img, [mountains], (140, 110, 100))
    cv2.rectangle(img, (0, 165), (w, h), (60, 160, 80), -1)  # ground
    cv2.rectangle(img, (360, 150), (378, 250), (40, 60, 90), -1)  # tree trunk
    cv2.circle(img, (369, 135), 42, (40, 120, 40), -1)  # tree crown
    cv2.rectangle(img, (60, 190), (150, 250), (70, 80, 200), -1)  # house
    return img


@pytest.fixture
def landscape_png(tmp_path):
    path = tmp_path / "landscape.png"
    cv2.imwrite(str(path), draw_landscape())
    return path


# Where draw_character() puts the joints, in its own pixel coordinates (character's left = image right).
CHARACTER_KEYPOINTS = {
    "nose": (120, 62), "left_ear": (150, 60), "right_ear": (90, 60),
    "left_shoulder": (160, 102), "right_shoulder": (80, 102),
    "left_elbow": (190, 140), "right_elbow": (50, 140),
    "left_wrist": (212, 172), "right_wrist": (28, 172),
    "left_hip": (145, 205), "right_hip": (95, 205),
    "left_knee": (155, 268), "right_knee": (85, 268),
    "left_ankle": (160, 325), "right_ankle": (80, 325),
}


@pytest.fixture
def fake_pose(monkeypatch, character_png):
    """Make analyze.detect_pose return the known joints of draw_character (MediaPipe needs a download)."""
    import analyze
    from preprocess import preprocess

    ox, oy = preprocess(str(character_png), bg="threshold").offset
    kp = {k: [x - ox, y - oy, 0.99] for k, (x, y) in CHARACTER_KEYPOINTS.items()}
    monkeypatch.setattr(analyze, "detect_pose", lambda rgb, alpha=None, variant="full": dict(kp))
    return kp
