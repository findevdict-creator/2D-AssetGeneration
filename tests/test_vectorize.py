import cv2
import numpy as np

import vectorize
from schema import CharacterDoc, Layer, Part, Stroke


def test_trace_skeleton_line_and_loop():
    sk = np.zeros((80, 80), bool)
    cv2.line(sk.view(np.uint8), (5, 5), (70, 40), 1, 1)
    cv2.circle(sk.view(np.uint8), (40, 60), 12, 1, 1)
    paths = vectorize.trace_skeleton(sk, min_length=4)
    lengths = sorted(len(p) for p in paths)
    assert len(paths) >= 2
    assert lengths[-1] >= 60  # the long line is one path, not shattered
    covered = {(int(x), int(y)) for p in paths for x, y in p}
    assert len(covered) >= 0.95 * sk.sum()


def test_trace_skeleton_junction():
    sk = np.zeros((60, 60), np.uint8)
    cv2.line(sk, (5, 30), (55, 30), 1, 1)
    cv2.line(sk, (30, 30), (30, 55), 1, 1)
    paths = vectorize.trace_skeleton(sk.astype(bool), min_length=3)
    assert len(paths) == 3  # a T junction has three branches


def test_split_by_labels():
    labels = np.zeros((10, 40), np.int16)
    labels[:, 20:] = 1
    pts = np.stack([np.arange(40, dtype=np.float32), np.full(40, 5, np.float32)], 1)
    pieces = vectorize.split_by_labels(pts, labels, closed=False)
    assert [p[0] for p in pieces] == [0, 1]
    assert sum(len(p[1]) for p in pieces) >= 40


def test_parse_svg_path_relative_and_curves():
    subs = vectorize.parse_svg_path("M40,10l9,2l6,4l-15-6Z M0,0L10,0C10,5 5,10 0,10Z")
    assert len(subs) == 2
    np.testing.assert_allclose(subs[0][1], [49, 12])
    np.testing.assert_allclose(subs[1][-1], [0, 10], atol=1e-5)


def test_quantize_palette():
    rgb = np.zeros((20, 20, 3), np.uint8)
    rgb[:, :10] = (255, 0, 0)
    rgb[:, 10:] = (0, 0, 255)
    q, pal = vectorize.quantize(rgb, np.ones((20, 20), bool), k=2)
    assert len(pal) == 2 and set(np.unique(q)) == {0, 1}


def test_schema_roundtrip(tmp_path):
    doc = CharacterDoc(width=10, height=20, keypoints={"neck": [1, 2, 1]})
    doc.parts.append(Part("head", 3, [Layer("lines", [Stroke([[0, 0], [1, 1]], width=3)])]))
    doc.save(tmp_path / "d.json")
    back = CharacterDoc.load(tmp_path / "d.json")
    assert back.to_dict() == doc.to_dict()
    assert back.stats()["lines"] == 1


def test_fills_keep_islands_inside_same_colour_ring():
    rgb = np.full((80, 80, 3), 200, np.uint8)
    cv2.circle(rgb, (40, 40), 30, (20, 20, 20), 4)  # dark ring
    cv2.circle(rgb, (40, 40), 5, (20, 20, 20), -1)  # dark "eye" inside it
    alpha = np.full((80, 80), 255, np.uint8)
    fills = vectorize.extract_fills(rgb, alpha, n_colors=2, min_area=20)
    dark = [f for f in fills if f.color[0] < 0.2]
    assert len(dark) == 2
