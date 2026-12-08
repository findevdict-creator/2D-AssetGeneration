"""The exported .blend is animator-ready: reopened from disk, it holds one asset collection with
a root-bone rig, IK/FK switches, bone shapes, 2D locks, clean names and packed data."""

import importlib.util

import pytest

HAS_BPY = importlib.util.find_spec("bpy") is not None


def test_side_aware_layer_names():
    pytest.importorskip("bpy")
    from gp_builder import far_side_suffix, layer_kind, layer_name, split_side

    assert split_side("upper_arm.L") == ("upper_arm", ".L") and split_side("torso") == ("torso", "")
    assert layer_name("upper_arm.L", "lines") == "upper_arm_lines.L"
    assert layer_name("torso", "fills") == "torso_fills"
    assert [layer_kind(n) for n in ("upper_arm_caps.L", "torso_fills", "body.lines")] == ["caps", "fills", "lines"]
    assert far_side_suffix("left") == ".L" and far_side_suffix("none") == ""


@pytest.fixture
def exported(character_png, fake_pose, tmp_path):
    import bpy

    import main

    out = tmp_path / "hero.blend"
    assert main.main([str(character_png), "--style", "both", "--bg", "threshold", "--name", "Hero",
                      "--animate", "--out", str(out)]) == 0
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.open_mainfile(filepath=str(out))
    return bpy


@pytest.mark.skipif(not HAS_BPY, reason="bpy not installed")
def test_export_is_one_asset(exported):
    D = exported.data
    coll = D.collections["Hero"]
    assert {o.name for o in coll.objects} == {"Hero", "Hero_rig", "Hero_reference"}
    assert [c.name for c in coll.children] == ["Hero_rig_widgets"]
    assert coll.asset_data is not None and "rigged" in coll.asset_data.tags
    assert tuple(coll.preview.image_size) == (256, 256) and max(coll.preview.image_pixels_float[3::4]) > 0.9
    assert tuple(coll.instance_offset) == (0, 0, 0)
    for obj in coll.all_objects:
        assert tuple(obj.scale) == (1, 1, 1)
    assert exported.context.scene.unit_settings.system == "METRIC"
    assert all(img.packed_file is not None for img in D.images)
    ref = D.objects["Hero_reference"]
    assert ref.hide_viewport and ref.hide_render and ref.parent.name == "Hero_rig"


@pytest.mark.skipif(not HAS_BPY, reason="bpy not installed")
def test_export_naming_and_order(exported):
    gp = exported.data.objects["Hero"]
    names = [l.name for l in gp.data.layers]
    assert "upper_arm_lines.L" in names and "torso_fills" in names
    # inside every part: caps, fills, lines from bottom to top
    for group in gp.data.layer_groups:
        kinds = [l.name for l in gp.data.layers if l.parent_group == group]
        order = [k for k in ("caps", "fills", "lines") if any(k in n for n in kinds)]
        assert [next(k for k in ("caps", "fills", "lines") if k in n) for n in kinds] == order
    assert all(m.name.startswith(("Hero_fill_", "Hero_line_")) for m in gp.data.materials)
    assert {v.name for v in gp.vertex_groups} >= {"upper_arm.L", "upper_arm.R", "shin.L", "shin.R"}
    assert [m.type for m in gp.modifiers] == ["GREASE_PENCIL_ARMATURE"]
    assert exported.utils.flip_name("upper_arm_lines.L") == "upper_arm_lines.R"


@pytest.mark.skipif(not HAS_BPY, reason="bpy not installed")
def test_export_rig_controls(exported):
    bpy = exported
    arm = bpy.data.objects["Hero_rig"]
    bones = arm.data.bones
    assert bones["root"].parent is None and bones["torso"].parent.name == "root"
    assert [b.name for b in bones if b.parent is None] == ["root"]
    assert not bones["foot_ik.L"].use_deform and bones["thigh.L"].use_deform
    assert {c.name for c in arm.data.collections} == {"Controls", "FK", "IK"}
    pb = arm.pose.bones
    assert all(p.custom_shape is not None for p in pb)
    assert tuple(pb["forearm.L"].lock_rotation) == (True, True, False) and pb["forearm.L"].rotation_mode == "XYZ"
    assert dict(pb["root"].items()) == {"ik_arm.L": 0.0, "ik_arm.R": 0.0, "ik_leg.L": 1.0, "ik_leg.R": 1.0}
    # demo animation kept as its own action, unassigned: the file opens in the rest pose
    assert arm.animation_data is None or arm.animation_data.action is None
    assert bpy.data.actions["Hero_demo_wave"].use_fake_user

    vl = bpy.context.view_layer
    vl.update()
    for b in bones:  # IK with the fitted pole angles leaves the rest pose untouched
        assert (pb[b.name].tail - b.tail_local).length < 1e-3
    for target, lower, prop in (("foot_ik.L", "shin.L", "ik_leg.L"), ("hand_ik.R", "forearm.R", "ik_arm.R")):
        pb["root"][prop] = 1.0
        pb[target].location = (0.05, -0.12, 0.0)
        vl.update()
        assert (pb[lower].tail - pb[target].head).length < 1e-3  # reaches the target
        assert abs(pb[lower].head.y) < 1e-4  # and stays in the picture plane
        pb["root"][prop] = 0.0
        arm.update_tag()  # a Python write doesn't tag the object for the driver (the UI does)
        vl.update()
        assert (pb[lower].tail - bones[lower].tail_local).length < 1e-3  # FK again: rest pose


@pytest.mark.skipif(not HAS_BPY, reason="bpy not installed")
def test_far_side_draws_behind_torso(character_png, fake_pose):
    import gp_builder
    from pipeline import Options, image_to_doc

    doc = image_to_doc(str(character_png), Options(style="lineart", bg="threshold"))
    gp_builder.reset_scene()
    obj, _ = gp_builder.build_grease_pencil(doc, far_side="left")
    groups = [g.name for g in obj.data.layer_groups]
    assert groups.index("upper_arm.L") < groups.index("torso") < groups.index("upper_arm.R")
    assert groups.index("thigh.L") < groups.index("thigh.R")
