# 2D Asset Generation: image to Blender Grease Pencil character

Turn a character image into a layered, optionally rigged **Grease Pencil v3**
object, fully headless, with Blender's `bpy` pip module (no Blender UI, no addon).

```bash
python main.py input.png --style lineart --out char.blend
```

![input, body-part segmentation, Blender render](docs/astronaut_pipeline.jpg)

*Input (NASA public-domain photo from `skimage.data`), automatic body-part split,
and the EEVEE render of the generated Grease Pencil object (`--style both`).*

![demo wave animation on the auto rig](docs/astronaut_rig_frames.jpg)

*Frames from `--mp4`: the armature built from the pose keypoints driving the part layers.*

## Pipeline

| # | Stage | Module | Needs bpy |
|---|-------|--------|-----------|
| 1 | Preprocess: background removal (alpha / rembg model / threshold), resize, edge defringe, bilateral denoise, crop | `preprocess.py` | no |
| 2 | Analyze: pose keypoints (MediaPipe or RTMW/RTMPose), body-part segmentation (nearest bone, clothing parsing or SAM) | `analyze.py` | no |
| 3 | Vectorize: lines (XDoG / dark-ink / Canny / learned line art, skeletonize, trace, simplify), per-part base fills and joint caps, detail fills (k-means in Lab, contours; or vtracer) | `vectorize.py` | no |
| 4 | Intermediate JSON: parts, layers, strokes `{points, color, width, fill}` | `schema.py`, glued by `pipeline.py` | no |
| 5 | Builder: GP object, a layer group per part with `fills` and `lines` layers, materials, pixel to XZ mapping | `gp_builder.py` | yes |
| 6 | Rig (optional): armature from keypoints, smooth (blended at joints) or rigid vertex groups, GP armature modifier, demo animation | `rig.py`, `skinning.py` | yes |
| 7 | Output: orthographic front camera, PNG / MP4 render, `.blend` | `render.py` | yes |

`main.py` is the CLI. `models.py` lists the selectable models of every stage. `preview.py` draws a doc with OpenCV so you can tune stages 1 to 4 without Blender.

Stages 1 to 4 never import `bpy`, so they can run in another environment, and the JSON can be edited by hand and rebuilt with `--from-json`.

## Install

**Pinned: `bpy==5.3.0`, which requires CPython 3.13** (the bpy wheel is built for exactly
the Python version that Blender bundles; it will not install on 3.12 or 3.14).

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # requirements-dev.txt adds pytest
```

Headless Linux (servers, CI, containers): rendering needs EGL. Install Mesa and it renders on the CPU:

```bash
sudo apt-get install libegl1 libgles2 libegl-mesa0 libgl1-mesa-dri
```

Building the `.blend` works without them; only `--png` / `--mp4` need a GPU context.
MediaPipe also needs `libegl1` and `libgles2` even without rendering.

Optional RTMW / RTMPose pose models (recommended for stylised art):

```bash
pip install --no-deps -r requirements-pose.txt   # --no-deps keeps the headless OpenCV
```

Model files download on first use: MediaPipe's `.task` files and the Informative Drawings
line model into `~/.cache/gp_pipeline` (override with `GP_PIPELINE_MODELS`), rembg models
(background, clothing parsing, SAM) into `~/.rembg/models` (override with `REMBG_HOME`),
RTMW/RTMPose into `~/.cache/rtmlib`.

## Models

Every model stage is selectable. `python main.py --list-models` prints the full list as JSON
(per stage: CLI flag, default, and for each choice its id, label, description, download size,
weights source and whether it can run in this install); `models.catalog()` returns the same dict.
The CLI options are built from that list, so `--help` and the JSON never disagree.

| Stage | Flag | Default | Choices |
|-------|------|---------|---------|
| Background | `--bg-model` | `isnet-anime` | `isnet-anime`, `birefnet-general`, `birefnet-general-lite`, `birefnet-portrait`, `isnet-general-use`, `u2net`, `u2net_human_seg` |
| Pose | `--pose-model` | `auto` | `auto` (MediaPipe, then RTMW if it finds nobody), `mediapipe-full/heavy/lite`, `rtmw`, `rtmpose`, `none` |
| Parts | `--parts-model` | `cloth` | `cloth` (U²-Net clothing parsing + nearest bone), `geometric` (nearest bone), `sam` (experimental) |
| Lines | `--line-method` | `xdog` | `xdog`, `dark`, `canny`, `informative` (learned line art) |
| Fills | `--vectorizer` | `builtin` | `builtin` (k-means), `vtracer` |
| Skinning | `--skinning` | `smooth` | `smooth`, `rigid` |

Notes from the cartoon turnaround test sheet: IS-Net anime cuts out drawn characters without
the light halo U²-Net leaves; XDoG gives one centre line per ink line (Canny gives two);
clothing parsing puts the hoodie/trousers split on the real hem. RTMW is trained on 14 datasets
including Human-Art (cartoons, paintings), and its person box comes from the alpha mask, so no
person detector has to recognise the cartoon. SAM splits a one-piece outfit poorly (sleeve vs.
torso), so it stays experimental.

Output quality fixes that are always on (switch off with `--no-defringe`, `--no-base-fill`, `--no-joint-caps`):
anti-aliased edge pixels take the nearest inner colour (no light specks at the silhouette),
each part gets a flat underlay in its main colour (no background showing between fill regions),
and the part behind each joint gets a cap (on its own `caps` layer, kept rigid) that shows when the
limb in front rotates away. With `--skinning smooth` points near a joint are shared 50/50 between
the two bones there, fading out over 35% of the child bone's length.

## Usage

```bash
# Line art only (milestone 1)
python main.py hero.png --style lineart --out hero.blend

# Pick models per stage (see --list-models)
python main.py hero.png --style both --bg-model birefnet-general --pose-model rtmw --parts-model cloth --out hero.blend

# Black-ink drawings: threshold the dark pixels instead of XDoG
python main.py hero.png --style lineart --line-method dark --out hero.blend

# Flat-colour fills + lines, render a PNG
python main.py hero.png --style both --colors 10 --png hero.png --out hero.blend

# Rig it and render the demo wave to MP4 (--mp4 implies --rig --animate)
python main.py hero.png --style both --mp4 hero.mp4 --out hero.blend

# Stages 1-4 only: JSON + raster previews, no Blender
python main.py hero.png --style both --json-only --json hero.json --preview prev.png --parts-preview parts.png

# Rebuild from (possibly hand-edited) JSON
python main.py --from-json hero.json --rig --out hero.blend
```

Useful knobs: `--bg {auto,alpha,rembg,threshold,none}`, `--no-parts`, `--canny LOW HIGH`, `--colors` (default 12),
`--epsilon` (simplification, px), `--smooth` (Chaikin iterations), `--line-width`,
`--min-area`, `--vectorizer vtracer`, `--height` (Blender units), `--engine {eevee,workbench,cycles}`,
`--resolution`, `--opaque`. Run `python main.py -h` for the full list.

## Intermediate JSON

```json
{
  "version": 1, "source": "hero.png", "width": 512, "height": 768,
  "keypoints": {"left_shoulder": [210.4, 180.2, 0.98], "neck": [...], "hip_mid": [...]},
  "meta": {"style": "both", "bg_method": "rembg", ...},
  "parts": [
    {"name": "torso", "z": 2, "layers": [
      {"name": "fills", "strokes": [{"points": [[x, y], ...], "color": [r, g, b, a], "width": 0, "fill": true, "closed": true}]},
      {"name": "lines", "strokes": [{"points": [...], "color": [0.06, 0.05, 0.05, 1], "width": 2.0, "fill": false, "closed": false}]}
    ]}
  ]
}
```

Pixel coordinates (y down), sRGB colours in 0..1, widths in pixels. Parts are drawn by ascending `z`
(legs, torso, head, arms); within a layer, later strokes are on top. Part names are also bone names:
`head, torso, upper_arm.L/R, forearm.L/R, thigh.L/R, shin.L/R` (`body` when no pose is found).

## Grease Pencil v3 notes (Blender 4.3+)

The GP data model was rewritten in Blender 4.3 and changed again in 5.x. Things this code relies on:

- Data block: `bpy.data.grease_pencils` in 5.x; it was `bpy.data.grease_pencils_v3` in 4.3 to 4.5.
  The v2 API (`frame.strokes.new()`, `stroke.points.add()`) is gone.
- `layer.frames.new(n).drawing` stores strokes as curve attributes. We call `drawing.add_strokes(sizes)`
  and bulk-write `position`, `radius`, `opacity`, `material_index`, `cyclic` with `foreach_set`.
- **Fills (5.1+)**: a stroke is filled when its `fill_id` curve attribute is non-zero; `hide_stroke`
  hides its outline. Material `show_fill` / `show_stroke` are deprecated and ignored (we still set them on older versions).
- Layers default to `use_lights=True`, which renders black in a scene without lights; we turn it off.
- Point `opacity` must be written explicitly or new points render nearly transparent.
- Layer groups (`gp.layer_groups.new`) hold each part; `gp.layers` is ordered bottom to top.
- Skinning: `obj.vertex_groups.new()` + `drawing.set_vertex_weights()` + a `GREASE_PENCIL_ARMATURE` modifier.

To target **Blender 4.5 LTS** instead (Python 3.11, `pip install bpy==4.5.*`), the builder already
picks `grease_pencils_v3`; fills there use the material `show_fill` flag. That path is not tested in CI yet.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

The tests draw a synthetic cartoon, so they need no downloads when run with `--bg threshold`-style options;
the Blender test is skipped if `bpy` isn't installed. They build and save a `.blend` but do not render.

## Limitations and next steps

- Clothing parsing only knows upper / lower garments; within a garment (sleeve vs. torso) parts are
  still split by the nearest bone, so arms crossing the torso can land in the wrong part.
- MediaPipe is trained on photos; on stylised cartoons it may find no pose (`auto` then tries RTMW,
  if installed). On back views MediaPipe can swap left and right legs.
- Joint caps hide tears but can show as a small bump of colour outside the silhouette at extreme bends.
- Fills are flat k-means colours; gradients posterise. Raise `--colors` or use `--vectorizer vtracer`.
