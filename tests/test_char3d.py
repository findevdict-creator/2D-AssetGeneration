"""3D pipeline: geometry, skeleton, colours and the Blender build, on the CPU (no model weights).

The GPU model wrappers are exercised through a fake SAM 3D Body; the real models need a GPU
and multi-GB downloads, so they are not run here.
"""

import json

import cv2
import numpy as np
import pytest

from conftest import draw_character

from char3d import geometry, meshgen, registry, skeleton
from char3d.doc import Character3D
from char3d.pipeline import Options3D, run


@pytest.fixture(scope="module")
def figure(tmp_path_factory):
    p = tmp_path_factory.mktemp("fig") / "fig.png"
    cv2.imwrite(str(p), draw_character())
    return str(p)


@pytest.fixture(scope="module")
def doc(figure):
    return run(figure, Options3D(mesh_model="inflate", skeleton_model="template", bg="threshold", height=1.8))


def _box(center, size):
    c, s = np.asarray(center, float), np.asarray(size, float) / 2
    v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * s + c
    f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                  [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return v, f


def test_ray_intervals_two_boxes():
    v1, f1 = _box([0, 0, 0], [1, 1, 1])
    v2, f2 = _box([0, 3, 0], [1, 2, 1])
    v, f = np.vstack([v1, v2]), np.vstack([f1, f2 + 8])
    iv = geometry.ray_intervals(v, f, np.array([0.1, 0.2]), "front")
    assert len(iv) == 2
    assert iv[0] == pytest.approx((-0.5, 0.5)) and iv[1] == pytest.approx((2.0, 4.0))
    assert geometry.ray_intervals(v, f, np.array([5.0, 0.0]), "front") == []


def test_auto_orient_recovers_rotation(doc):
    """Rotate the (asymmetric up/down) inflated figure into a Y-up frame and find it again."""
    p = doc.parts[0]
    mask = cv2.cvtColor(draw_character(), cv2.COLOR_BGR2GRAY) < 250
    mask = (mask * 255).astype(np.uint8)
    rotated = p.verts @ geometry.Y_UP_FRONT_PZ  # inverse rotation (orthonormal)
    rot, rep = geometry.auto_orient(rotated, p.faces, mask, prior=None)
    back = rotated @ rot.T
    assert rep["iou"] > 0.8
    # up axis recovered (front/back may mirror for a symmetric figure)
    assert np.allclose(rot[2], geometry.Y_UP_FRONT_PZ[2])
    assert back[:, 2].max() - back[:, 2].min() == pytest.approx(np.ptp(p.verts[:, 2]), rel=1e-6)


def test_template_keypoints_are_sided():
    alpha = (cv2.cvtColor(draw_character(), cv2.COLOR_BGR2GRAY) < 250).astype(np.uint8) * 255
    kp = skeleton.template_keypoints(alpha)
    assert skeleton.usable(kp)
    # character's left is image right
    assert kp["left_shoulder"][0] > kp["right_shoulder"][0]
    assert kp["left_ankle"][1] > kp["left_knee"][1] > kp["left_hip"][1] > kp["left_shoulder"][1]


def test_pipeline_doc(doc, tmp_path):
    st = doc.stats()
    assert st["parts"] == 1 and st["faces"] > 1000 and st["bones"] == 20
    v = doc.parts[0].verts
    assert np.ptp(v[:, 2]) == pytest.approx(1.8, rel=1e-3) and v[:, 2].min() == pytest.approx(0, abs=1e-6)
    j = {k: np.array(x) for k, x in doc.joints.items()}
    assert j["left_wrist"][0] > 0 > j["right_wrist"][0]  # .L at +X
    assert j["head_top"][2] > j["neck"][2] > j["pelvis"][2] > j["left_knee"][2] > j["left_ankle"][2]
    assert j["left_toe"][1] < j["left_ankle"][1]  # toes point forward (-Y)
    # every bone joint sits inside the mesh along the front ray
    for name in ("pelvis", "left_elbow", "right_knee"):
        iv = geometry.ray_intervals(v, doc.parts[0].faces, j[name][[0, 2]], "front")
        assert any(a <= j[name][1] <= b for a, b in iv), name
    # shirt colour on the front of the chest (BGR (200,120,40) drawn -> RGB (40,120,200))
    c = doc.parts[0].colors
    chest = (np.abs(v[:, 0]) < 0.08) & (np.abs(v[:, 2] - j["chest"][2]) < 0.05) & (v[:, 1] < j["chest"][1])
    assert np.abs(np.median(c[chest, :3], 0) - [40, 120, 200]).max() < 30
    # the unseen back is filled from nearby colours, not left black or white
    back = (np.abs(v[:, 0]) < 0.08) & (np.abs(v[:, 2] - j["chest"][2]) < 0.05) & (v[:, 1] > j["chest"][1])
    assert np.abs(np.median(c[back, :3], 0) - [40, 120, 200]).max() < 60

    path = doc.save(tmp_path / "c.json")
    again = Character3D.load(path)
    assert again.stats() == st and again.front_rgba is not None
    assert json.loads(path.read_text())["bones"][0]["name"] == "root"
    if doc.export_glb(tmp_path / "m.glb") is not None:
        assert (tmp_path / "m.glb").stat().st_size > 1000


def test_registry_and_cli():
    import main3d

    cat = registry.catalog()
    mesh = {c["id"]: c for c in cat["mesh"]["choices"]}
    assert mesh["inflate"]["available"] and mesh["hunyuan3d-mini-turbo"]["vram_gb"] <= 8
    assert all(c["vram_gb"] <= 8 for c in mesh.values())  # everything offered fits an 8 GB card
    a = main3d.parse_args(["x.png", "--mesh-model", "partcrafter", "--num-parts", "8", "--mp4", "a.mp4"])
    assert a.animate and a.num_parts == 8 and a.out is None


def test_gpu_models_fail_clearly_without_gpu(figure, monkeypatch):
    monkeypatch.delenv("PARTCRAFTER_ROOT", raising=False)
    from char3d.views import load_views

    views = load_views(figure, bg="threshold")
    with pytest.raises(RuntimeError):
        meshgen.generate("partcrafter", views, meshgen.MeshOptions())


def test_sam_body_path_with_fake_model(figure, monkeypatch):
    """SAM 3D Body as skeleton for another mesh: its 3D joints become depth hints."""
    from char3d import pipeline

    def fake(front, opt):
        kp = skeleton.template_keypoints(front.alpha)
        k3 = {n: [(v[0] - 120) / 200, 2.0, -(v[1] - 180) / 200] for n, v in kp.items()}
        return {"keypoints_2d": kp, "keypoints_3d": k3, "verts": None, "faces": None}

    monkeypatch.setattr(meshgen, "sam3d_body", fake)
    d = run(figure, Options3D(mesh_model="inflate", skeleton_model="sam3d-body", bg="threshold"))
    assert d.meta["skeleton"] == "sam3d-body" and len(d.bones) == 20
    # the hint lands the 3D keypoints on the 2D ones in the mesh's front plane
    from char3d.views import load_view

    front = load_view("front", figure, bg="threshold")
    body = fake(front, None)
    v = d.parts[0].verts
    fit = geometry.View.fit("front", v, front.alpha)
    hint = pipeline._sam_hint(body["keypoints_2d"], body["keypoints_3d"], fit, v)
    want = fit.to_plane(np.array(body["keypoints_2d"]["left_wrist"][:2]))[0]
    assert np.allclose([hint["left_wrist"][0], hint["left_wrist"][2]], want, atol=1e-6)


bpy = pytest.importorskip("bpy")


def test_blender_build(doc, tmp_path):
    from char3d import builder

    res = builder.build(doc, name="Hero", skinning="heat", faces=20000, animate=True, front_rgba=doc.front_rgba)
    arm, objs, coll = res["armature"], res["objects"], res["collection"]
    names = {b.name for b in arm.data.bones}
    assert {"root", "pelvis", "head", "upper_arm.L", "shin.R", "foot.L", "hand_ik.L", "knee_pole.R"} <= names
    assert not arm.data.bones["hand_ik.L"].use_deform and arm.data.bones["thigh.L"].use_deform
    shin = arm.pose.bones["shin.L"].constraints["IK"]
    assert shin.subtarget == "foot_ik.L" and shin.pole_subtarget == "knee_pole.L"
    assert arm.pose.bones["root"]["ik_leg.L"] == 1.0 and arm.pose.bones["root"]["ik_arm.L"] == 0.0
    assert arm.animation_data and len(arm.animation_data.drivers) >= 4
    obj = objs[0]
    assert len(obj.data.polygons) <= 21000 and obj.parent == arm
    assert any(m.type == "ARMATURE" and m.object == arm for m in obj.modifiers)
    unweighted = sum(1 for v in obj.data.vertices if sum(g.weight for g in v.groups) < 1e-3)
    assert unweighted == 0
    assert "Col" in obj.data.color_attributes
    assert coll.asset_data is not None and tuple(obj.scale) == (1, 1, 1)
    # rest pose is preserved at frame 1 with the IK on: the knee and foot don't move
    bpy.context.scene.frame_set(1)
    for n in ("shin.L", "foot.R"):
        pb, b = arm.pose.bones[n], arm.data.bones[n]
        assert np.allclose(pb.tail, b.tail_local, atol=0.03), n
    builder.export(str(tmp_path / "hero.glb"), "glb", objs, arm)
    assert (tmp_path / "hero.glb").stat().st_size > 10000


def test_cli_end_to_end(figure, tmp_path):
    import main3d

    rc = main3d.main([figure, "--mesh-model", "inflate", "--skeleton-model", "template", "--bg", "threshold",
                      "--faces", "8000", "--json", str(tmp_path / "c.json"), "--out", str(tmp_path / "c.blend"),
                      "--fbx", str(tmp_path / "c.fbx")])
    assert rc == 0
    assert (tmp_path / "c.blend").stat().st_size > 10000 and (tmp_path / "c.fbx").stat().st_size > 10000
