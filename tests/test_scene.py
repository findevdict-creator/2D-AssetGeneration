import importlib.util
import json

import numpy as np
import pytest

import depth
import layering
from scene_schema import SceneDoc, SceneItem, parse_item_spec

HAS_BPY = importlib.util.find_spec("bpy") is not None


def _opt(**kw):
    return layering.LayerOptions(depth_model="gradient", **kw)


def test_gradient_depth_is_near_at_bottom():
    rgb = np.full((60, 80, 3), 128, np.uint8)
    d, used = depth.estimate(rgb, "gradient")
    assert used == "gradient" and d.shape == (60, 80)
    assert d[-5:].mean() > d[:5].mean() + 0.5


def test_depth_falls_back_when_model_missing(monkeypatch):
    def boom(*a, **k):
        raise OSError("no network")

    monkeypatch.setattr(depth, "onnx_depth", boom)
    _, used = depth.estimate(np.zeros((20, 20, 3), np.uint8), "depth-anything-v2-small")
    assert used == "gradient"
    with pytest.raises(OSError):
        depth.estimate(np.zeros((20, 20, 3), np.uint8), "depth-anything-v2-small", fallback=False)


def test_onnx_depth_preprocessing(monkeypatch):
    """Depth Anything input: ImageNet-normalized NCHW, sides multiples of 14; output resized back."""
    seen = {}

    class FakeSession:
        def get_inputs(self):
            return [type("I", (), {"name": "pixel_values"})()]

        def run(self, _, feeds):
            x = feeds["pixel_values"]
            seen["shape"] = x.shape
            h, w = x.shape[2:]
            return [np.tile(np.linspace(0, 5, h, dtype=np.float32)[:, None], (1, 1, w))]

    monkeypatch.setitem(depth._SESSIONS, "depth-anything-v2-small", FakeSession())
    d = depth.onnx_depth(np.zeros((300, 500, 3), np.uint8), depth.MODELS["depth-anything-v2-small"])
    n, c, h, w = seen["shape"]
    assert (n, c) == (1, 3) and h % 14 == 0 and w % 14 == 0 and min(h, w) == 518
    assert d.shape == (300, 500) and d[-1].mean() > d[0].mean()


def test_band_regions_orders_far_to_near():
    near = np.repeat(np.array([0.1, 0.5, 0.9], np.float32), 20)[:, None].repeat(30, 1)
    regions = (np.arange(60) // 5)[:, None].repeat(30, 1)
    labels, per = layering.band_regions(regions, near, 3)
    assert labels[0, 0] == 0 and labels[30, 0] == 1 and labels[-1, 0] == 2
    assert per == sorted(per)


def test_masks_to_regions_small_masks_win():
    big = np.zeros((10, 10), bool)
    big[:, :6] = True
    small = np.zeros((10, 10), bool)
    small[2:4, 2:4] = True
    reg = layering.masks_to_regions([big, small], (10, 10))
    assert reg[3, 3] != reg[8, 1] and (reg >= 0).all()
    assert len(np.unique(reg)) == 3  # big, small, and the uncovered right side


def test_split_scene(landscape_png):
    split = layering.split_scene(str(landscape_png), _opt(n_layers=3))
    assert split.names == ["background", "midground", "foreground"]
    assert split.layer_nearness == sorted(split.layer_nearness)
    bg, *rest = split.docs
    # Backdrop covers the whole frame (base rectangle first) and every layer uses frame pixel coordinates.
    first = bg.parts[0].layer("fills").strokes[0]
    assert first.points == [[0, 0], [bg.width, 0], [bg.width, bg.height], [0, bg.height]]
    assert all((d.width, d.height) == (bg.width, bg.height) for d in rest)
    assert all(d.stats()["fills"] > 0 for d in split.docs)
    scene = layering.layers_to_scene(split, ["b.json", "m.json", "f.json"], _opt())
    depths = [it.depth for it in scene.items]
    assert depths[0] > depths[1] > depths[2] > 0
    assert layering.preview_layers(split).shape[1] == 3 * bg.width


def test_list_models_is_json():
    models = layering.list_models()
    assert {"depth", "segmenter", "inpaint"} <= set(models)
    assert any(m["id"] == "depth-anything-v2-small" for m in models["depth"])
    json.dumps(models)


def test_scene_doc_roundtrip_and_spec(tmp_path):
    item = parse_item_spec("hero.json,x=0.2,y=0.9,h=0.3,anim=walk,to=0.8:0.9,flip=1")
    assert item.doc == "hero.json" and item.anchor == [0.2, 0.9] and item.flip and item.wants_rig
    assert [k.anchor for k in item.path] == [[0.2, 0.9], [0.8, 0.9]]
    prop = parse_item_spec("rock.png,kind=prop,h=0.1")
    assert prop.image == "rock.png" and not prop.wants_rig
    scene = SceneDoc(items=[item, prop])
    scene.save(tmp_path / "s.json")
    back = SceneDoc.load(tmp_path / "s.json")
    assert back.to_dict() == scene.to_dict()
    with pytest.raises(ValueError):
        SceneDoc.from_dict({"items": [{"name": "a", "doc": "x.json"}, {"name": "a", "doc": "y.json"}]})
    with pytest.raises(ValueError):
        SceneItem(name="x")


def test_scene_cli_models(capsys):
    import scene

    assert scene.main(["models"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert "walk" in [a["id"] for a in out["animations"]] and "pan" in out["camera_motions"]


@pytest.mark.skipif(not HAS_BPY, reason="bpy not installed")
def test_multiplane_projection_is_invariant():
    """A point pushed to any depth projects to the same screen position from the resting camera."""
    import scene_builder

    fr = scene_builder.Frame.for_scene(SceneDoc(frame=[1600, 900]))
    p0, _ = fr.place(0.3, 0.7, 0.0)
    for d in (-3.0, 5.0, 40.0):
        p, s = fr.place(0.3, 0.7, d)
        ray0, ray = p0 - fr.camera, p - fr.camera
        np.testing.assert_allclose(ray / ray[1], ray0 / ray0[1], atol=1e-9)
        assert s == pytest.approx((fr.distance + d) / fr.distance)


@pytest.mark.skipif(not HAS_BPY, reason="bpy not installed")
def test_camera_crop_keeps_backdrop_in_view():
    import scene_builder
    from scene_schema import CameraMotion

    fr = scene_builder.Frame(16.0, 9.0, 22.0)
    keys = scene_builder.motion_keys(CameraMotion("pan", "right", 0.2), fr, 48)
    assert keys[0][1] == pytest.approx(-keys[-1][1])
    c = scene_builder.crop_for_motion(keys, fr)
    assert c == pytest.approx(1 / (1 - 0.2))
    assert scene_builder.crop_for_motion(scene_builder.motion_keys(CameraMotion("dolly", "in", 0.3), fr, 48), fr) == 1.0
    assert scene_builder.crop_for_motion(scene_builder.motion_keys(CameraMotion("zoom", "out", 0.5), fr, 48), fr) == 1.0
    assert scene_builder.crop_for_motion(scene_builder.motion_keys(CameraMotion("dolly", "out", 0.3), fr, 48), fr) == 1.0


@pytest.mark.skipif(not HAS_BPY, reason="bpy not installed")
def test_build_scene_with_layers_and_rigged_character(landscape_png, character_png, fake_pose, tmp_path):
    import bpy

    import render
    import scene
    from pipeline import Options, image_to_doc

    image_to_doc(str(character_png), Options(style="both", bg="threshold")).save(tmp_path / "hero.json")
    out = tmp_path / "shot"
    assert scene.main([
        "split", str(landscape_png), "--out-dir", str(out), "--depth-model", "gradient",
        "--character", f"{tmp_path / 'hero.json'},x=0.2,y=0.9,h=0.4,anim=walk,to=0.7:0.9",
        "--prop", f"{tmp_path / 'hero.json'},name=statue,x=0.8,y=0.7,h=0.2,depth=8",
        "--camera", "pan", "--amount", "0.2", "--frames", "24", "--build", str(out / "shot.blend"),
    ]) == 0
    sc = SceneDoc.load(out / "scene.json")
    assert [it.kind for it in sc.items] == ["layer", "layer", "layer", "character", "prop"]
    assert not sc.item("hero").doc.startswith("/")  # stored relative to the scene file
    assert (out / "shot.blend").stat().st_size > 1000

    objs = bpy.data.objects
    assert {"background", "midground", "foreground", "hero", "hero_rig", "statue", "Camera"} <= set(objs.keys())
    assert objs["background"].location.y > objs["midground"].location.y > objs["foreground"].location.y > 0
    assert objs["background"].scale.x > objs["midground"].scale.x > 1.0
    rig_obj = objs["hero_rig"]
    assert objs["hero"].parent == rig_obj and "statue_rig" not in objs
    assert rig_obj.pose.bones["root"]["ik_leg.L"] == 0.0  # the walk keys FK, so its legs switched to FK
    scn = bpy.context.scene
    scn.frame_set(1)
    x0, thigh0 = rig_obj.location.x, rig_obj.pose.bones["thigh.L"].rotation_euler.z
    cam_x0 = scn.camera.location.x
    scn.frame_set(7)
    assert rig_obj.pose.bones["thigh.L"].rotation_euler.z != pytest.approx(thigh0)
    scn.frame_set(24)
    assert rig_obj.location.x > x0 + 1.0 and scn.camera.location.x > cam_x0
    assert not scn.render.film_transparent
    render.save_blend(tmp_path / "again.blend")


@pytest.mark.skipif(not HAS_BPY, reason="bpy not installed")
@pytest.mark.parametrize("name", ["idle", "wave", "walk", "run", "jump", "nod", "cheer", "dance", "flap"])
def test_animations_key_the_rig(character_png, fake_pose, name):
    import animations
    import gp_builder
    import rig
    from pipeline import Options, image_to_doc

    doc = image_to_doc(str(character_png), Options(style="lineart", bg="threshold"))
    gp_builder.reset_scene()
    obj, mapping = gp_builder.build_grease_pencil(doc)
    arm = rig.build_armature(doc, obj, mapping)
    assert sum(b.use_deform for b in arm.data.bones) == 10 and "root" in arm.pose.bones
    assert animations.apply(arm, name, 1, 48) >= 1
    assert arm.animation_data is not None


@pytest.mark.skipif(not HAS_BPY, reason="bpy not installed")
def test_animation_on_single_bone_rig(character_png):
    import animations
    import gp_builder
    import rig
    from pipeline import Options, image_to_doc

    doc = image_to_doc(str(character_png), Options(style="lineart", bg="threshold", parts=False))
    gp_builder.reset_scene()
    obj, mapping = gp_builder.build_grease_pencil(doc)
    arm = rig.build_armature(doc, obj, mapping)
    assert animations.apply(arm, "jump", 1, 36) == 1  # torso motion lands on the "body" bone
    with pytest.raises(ValueError):
        animations.apply(arm, "moonwalk")
