import importlib.util

import pytest

from pipeline import Options, image_to_doc
from preview import render_preview
from schema import CharacterDoc

HAS_BPY = importlib.util.find_spec("bpy") is not None


@pytest.mark.parametrize("style", ["lineart", "fill", "both"])
def test_image_to_doc(character_png, style):
    doc = image_to_doc(str(character_png), Options(style=style, bg="threshold", parts=False))
    st = doc.stats()
    assert st["strokes"] > 0
    if style != "fill":
        assert st["lines"] > 5
    if style != "lineart":
        assert st["fills"] >= 3
    img = render_preview(doc)
    assert img.shape[:2] == (doc.height, doc.width)
    CharacterDoc.from_dict(doc.to_dict())


def test_dark_line_method(character_png):
    doc = image_to_doc(str(character_png), Options(style="lineart", bg="threshold", parts=False, line_method="dark"))
    widths = [s.width for p in doc.parts for l in p.layers for s in l.strokes]
    assert widths and max(widths) > 1.0


@pytest.mark.skipif(not HAS_BPY, reason="bpy not installed")
def test_blender_build(character_png, tmp_path):

    import gp_builder
    import render
    import rig

    doc = image_to_doc(str(character_png), Options(style="both", bg="threshold", parts=False))
    gp_builder.reset_scene()
    obj, mapping = gp_builder.build_grease_pencil(doc, height=2.0)
    gp = obj.data
    assert [l.name for l in gp.layers] == ["body.fills", "body.lines"]
    fills = gp.layers["body.fills"].frames[0].drawing
    assert fills.attributes["fill_id"].data[0].value != 0
    zs = [v.vector[2] for v in gp.layers["body.lines"].frames[0].drawing.attributes["position"].data]
    assert 0 <= min(zs) and max(zs) <= 2.0 + 1e-4
    arm = rig.build_armature(doc, obj, mapping)
    assert arm is not None and obj.modifiers[0].type == "GREASE_PENCIL_ARMATURE"
    render.setup_camera(mapping)
    out = render.save_blend(tmp_path / "c.blend")
    assert out.exists() and out.stat().st_size > 1000
