"""Model registry, new classical stages and smooth skinning. No downloads needed."""

import importlib.util
import json

import cv2
import numpy as np
import pytest

import analyze
import main
import models
import vectorize
from pipeline import Options, image_to_doc
from preprocess import defringe_edges
from skinning import joint_weights

HAS_BPY = importlib.util.find_spec("bpy") is not None


def test_catalog_matches_cli_choices(capsys):
    cat = models.catalog()
    assert {"background", "pose", "parts", "lines", "fills", "skinning"} <= set(cat)
    parser = main.build_parser()
    by_flag = {f: a for a in parser._actions for f in a.option_strings}
    for stage, info in cat.items():
        ids = [c["id"] for c in info["choices"]]
        assert info["default"] in ids
        action = by_flag[info["flag"]]
        assert list(action.choices) == ids, stage
        assert action.default == info["default"]
        assert all(isinstance(c["available"], bool) for c in info["choices"])
    assert main.main(["--list-models"]) == 0
    assert json.loads(capsys.readouterr().out) == json.loads(json.dumps(cat))


def test_pipeline_defaults_come_from_registry():
    o = Options()
    assert (o.bg_model, o.pose_model, o.parts_model, o.line_method, o.vectorizer) == tuple(
        models.default(s) for s in ("background", "pose", "parts", "lines", "fills")
    )


def test_xdog_single_line_per_ink_stroke():
    img = np.full((120, 160, 3), 230, np.uint8)
    cv2.rectangle(img, (0, 60), (160, 120), (40, 80, 200), -1)  # colour edge, no ink
    cv2.line(img, (20, 30), (140, 30), (20, 20, 20), 3)  # ink line
    m = vectorize.line_mask(img, np.full((120, 160), 255, np.uint8), "xdog")
    assert m[25:36, 30:130].any(axis=0).mean() > 0.9  # the ink line is found
    # A strong colour edge gives at most one thin line (on its dark side), never a double edge like Canny.
    assert m[45:75, 30:130].any(axis=1).sum() <= 3
    lines = vectorize.extract_lines(img, np.full((120, 160), 255, np.uint8), method="xdog", outline=False)
    ink = [ln for ln in lines if np.ptp(ln.points[:, 0]) > 80 and abs(ln.points[:, 1].mean() - 30) < 5]
    assert len(ink) == 1 and ink[0].width > 2  # one centre line that keeps the ink width


def test_defringe_replaces_light_edge_pixels():
    rgb = np.full((50, 50, 3), 255, np.uint8)
    cv2.circle(rgb, (25, 25), 15, (30, 60, 200), -1)
    alpha = np.zeros((50, 50), np.uint8)
    cv2.circle(alpha, (25, 25), 17, 255, -1)  # mask 2 px wider than the colour: a white fringe
    out = defringe_edges(rgb, alpha)
    edge = (alpha > 127) & (np.linalg.norm(rgb.astype(int) - (255, 255, 255), axis=2) < 10)
    assert edge.any()
    assert (out[edge] == (30, 60, 200)).all()


def _two_part_scene():
    rgb = np.full((100, 100, 3), 255, np.uint8)
    alpha = np.zeros((100, 100), np.uint8)
    alpha[20:80, 20:80] = 255
    rgb[20:80, 20:50] = (200, 30, 30)  # part 0 (back)
    rgb[20:80, 50:80] = (30, 30, 200)  # part 1 (front)
    labels = np.full((100, 100), -1, np.int16)
    labels[20:80, 20:50] = 0
    labels[20:80, 50:80] = 1
    return rgb, alpha, labels


def test_underlays_base_and_caps():
    rgb, alpha, labels = _two_part_scene()
    kp = {"left_shoulder": [40, 30, 1], "right_shoulder": [60, 30, 1], "j": [50, 50, 1]}
    fills = vectorize.underlays(rgb, alpha, labels, ["torso", "upper_arm.L"], kp,
                                joints=[("torso", "upper_arm.L", "j")], part_z={"torso": 2, "upper_arm.L": 4},
                                min_area=5)
    base = [f for f in fills if f.order != vectorize.CAP_ORDER]
    caps = [f for f in fills if f.order == vectorize.CAP_ORDER]
    assert sorted(f.part for f in base) == [0, 1]
    assert np.allclose(base[0].color[:3], np.array([200, 30, 30]) / 255, atol=0.02)
    # The cap belongs to the part behind (torso), takes the front part's colour, and stays inside the two parts.
    assert len(caps) == 1 and caps[0].part == 0
    assert np.allclose(caps[0].color[:3], np.array([30, 30, 200]) / 255, atol=0.02)
    assert caps[0].points[:, 0].min() >= 19 and caps[0].points[:, 0].max() <= 81


def test_pipeline_puts_caps_on_their_own_layer(character_png):
    doc = image_to_doc(str(character_png), Options(style="fill", bg="threshold", parts=False))
    assert [l.name for l in doc.parts[0].layers] == ["fills"]  # one part: no joints, no caps
    first = doc.parts[0].layers[0].strokes[0]
    assert first.fill and len(first.points) > 10  # the base underlay comes first


def test_joint_weights_blend_at_joint():
    joints = [("upper_arm.L", "forearm.L", np.array([0.0, 0.0, 0.0]), 1.0)]
    pos = np.array([[0.0, 0, 0], [0.1, 0, 0], [1.0, 0, 0]])
    w = joint_weights(pos, "upper_arm.L", joints, blend=0.35)
    assert np.allclose(w["upper_arm.L"] + w["forearm.L"], 1.0)
    assert w["forearm.L"][0] == pytest.approx(0.5)
    assert 0 < w["forearm.L"][1] < 0.5
    assert w["forearm.L"][2] == 0
    # A bone that isn't at the joint keeps its points.
    assert np.allclose(joint_weights(pos, "head", joints)["head"], 1.0)


def test_cloth_constraint_and_fallback(monkeypatch):
    kp = {n: [0, 0, 0] for n in analyze.LANDMARKS}
    kp.update({"left_shoulder": [60, 40, 1], "right_shoulder": [40, 40, 1], "left_hip": [57, 80, 1],
               "right_hip": [43, 80, 1], "left_knee": [57, 110, 1], "right_knee": [43, 110, 1],
               "nose": [50, 20, 1]})
    alpha = np.zeros((140, 100), np.uint8)
    alpha[10:135, 30:70] = 255
    rgb = np.full((140, 100, 3), 128, np.uint8)
    cls = np.zeros((140, 100), np.uint8)
    cls[30:95, :] = 1  # upper garment reaches below the hips
    cls[95:, :] = 2
    monkeypatch.setattr(analyze, "cloth_classes", lambda *a: cls)
    labels, names = analyze.segment_parts(alpha, dict(kp), rgb=rgb, model="cloth")
    garment_hem = labels[88, 35:65]
    assert all(names[i].split(".")[0] in ("torso", "upper_arm", "forearm") for i in garment_hem)

    def boom(*a):
        raise RuntimeError("no network")

    monkeypatch.setattr(analyze, "cloth_classes", boom)
    labels2, _ = analyze.segment_parts(alpha, dict(kp), rgb=rgb, model="cloth")
    labels3, _ = analyze.segment_parts(alpha, dict(kp), rgb=rgb, model="geometric")
    assert (labels2 == labels3).all()


def test_rtm_keypoint_mapping(monkeypatch):
    class FakeRTM:
        def __init__(self, *a, **k):
            pass

        def __call__(self, img, bboxes):
            k = np.arange(133 * 2, dtype=float).reshape(1, 133, 2)
            return k, np.full((1, 133), 0.9)

    import sys
    import types

    monkeypatch.setitem(sys.modules, "rtmlib", types.SimpleNamespace(RTMPose=FakeRTM))
    analyze._rtm_cache.clear()
    kp = analyze.detect_pose(np.zeros((50, 40, 3), np.uint8), np.full((50, 40), 255, np.uint8), "rtmw")
    assert kp["left_shoulder"][:2] == [10.0, 11.0]  # COCO index 5
    assert kp["right_index"][:2] == [240.0, 241.0]  # whole-body index 120
    analyze._rtm_cache.clear()


@pytest.mark.skipif(not HAS_BPY, reason="bpy not installed")
def test_smooth_skinning_in_blender(character_png):
    import gp_builder
    import rig

    doc = image_to_doc(str(character_png), Options(style="both", bg="threshold", parts=False))
    # Fake a two-bone pose so the rig has a joint.
    h, w = doc.height, doc.width
    doc.keypoints = {"hip_mid": [w / 2, h * 0.9, 1], "neck": [w / 2, h * 0.3, 1], "head_top": [w / 2, 0, 1]}
    doc.parts[0].name = "torso"
    gp_builder.reset_scene()
    obj, mapping = gp_builder.build_grease_pencil(doc, height=2.0)
    arm = rig.build_armature(doc, obj, mapping, skinning="smooth")
    assert arm is not None and "torso" in obj.vertex_groups
