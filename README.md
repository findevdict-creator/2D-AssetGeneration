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
| 6 | Rig (optional): armature from keypoints with a root bone, IK/FK arms and legs, custom bone shapes and 2D locks; smooth (blended at joints) or rigid vertex groups, GP armature modifier, demo animation in its own action | `rig.py`, `skinning.py` | yes |
| 7 | Output: one asset collection (thumbnail, hidden reference image, packed data), orthographic front camera, PNG / MP4 render, `.blend` | `asset.py`, `render.py` | yes |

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
sudo apt-get install libegl1 libgles2 libegl-mesa0 libgl1-mesa-dri   # libgles2: MediaPipe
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
`--resolution`, `--opaque`, `--far-side {none,left,right}`, `--keep-animation`, `--no-reference`, `--no-asset`.
Run `python main.py -h` for the full list.

## The exported .blend (for animators, Blender 5)

The `.blend` is built so it can be dropped into another Blender 5 project and animated straight away.

**One asset.** Everything belongs to one collection named after the character (`--name`, default
`Character`): the Grease Pencil object `Character`, the rig `Character_rig`, a hidden child
collection `Character_rig_widgets` with the bone shapes, and the hidden reference image
`Character_reference`. The collection is marked as an asset with a thumbnail, description and tags,
so open the file as (or put it in) an Asset Library and drag the character in from the Asset Browser,
or use File > Link / Append > Collection. The camera stays outside the collection. `--no-asset` skips
the asset mark.

**Names.** Bones, vertex groups and layer groups share the part names with Blender's `.L`/`.R` suffix
(`upper_arm.L`, `forearm.R`, `thigh.L`, `shin.R`, `torso`, `head`), so X-Axis Mirror, Paste Pose
Flipped and Symmetrize work without setup. Layers are `<part>_<kind>.<side>` (`upper_arm_lines.L`,
`torso_fills`), materials `Character_fill_000` / `Character_line_000` (plain stroke/fill materials,
no node setups). `.L` is the character's own left, which is on the right of a front view.

**Rig** (`--rig`):

| Bone | Role |
|------|------|
| `root` | At the feet (the origin). Parent of everything; moves the whole character. Holds the IK/FK switches as custom properties `ik_arm.L/R`, `ik_leg.L/R` (1 = IK, 0 = FK; legs default to IK, arms to FK). They are library-overridable. |
| `torso`, `head`, `upper_arm.L/R`, `forearm.L/R`, `thigh.L/R`, `shin.L/R` | Deform / FK bones, heads on the detected joints (the rest pose is the drawn pose). Bone collection `FK`. |
| `hand_ik.L/R`, `foot_ik.L/R` | IK targets at the wrists (parent `torso`) and ankles (parent `root`). Bone collection `IK`. |
| `elbow_pole.L/R`, `knee_pole.L/R` | Pole targets in the picture plane; they set which way the joint bends. |

All bones lie in the XZ picture plane with their local Z axis pointing at the camera. Rotation is XYZ
Euler with X and Y locked, so a bone turns within the drawing around Z; movement along local Z (towards
the camera) is locked too. The IK chains are locked the same way, so IK keeps limbs flat. Bones have
custom shapes (ring for `root`, outlines for FK, squares for IK targets, diamonds for poles) and colours
(blue = left, red = right, yellow = centre). The strokes deform through an Armature modifier and vertex
groups (no bone parenting), so redrawing or adding strokes later only needs weights.

**Animation.** With `--animate` (or `--mp4`) the demo wave goes into its own action
`Character_demo_wave` with a fake user. The saved file opens in the rest pose with no action assigned;
pick the action in the Action Editor to see it, or pass `--keep-animation` to save it assigned. Keying FK
rotations on an IK chain does nothing while its switch is 1, so the built-in animations
(`animations.apply`, the demo, scenes) switch the chains they key to FK.

**Clean data.** The origin is at the feet (bottom centre of the drawing), every object has scale 1,
the scene uses metric units (1 unit = 1 m; `--height` is the character height in metres). Inside each
part the layers go joint caps, fills, lines from bottom to top; parts go legs, torso, head, arms.
For side and three-quarter views `--far-side left|right` puts that side's arm and leg behind the torso.
External data is packed. The source image (resized and cropped like stage 1, so it lines up with the
strokes) is packed into the hidden, unselectable image empty `Character_reference` behind the character;
unhide it in the outliner to trace over it, or leave it out with `--no-reference`.

Blender 5 only: Grease Pencil v3 data from Blender 5.x does not open in Blender 4.2 or older.

## Web UI and Docker

A small web app (`server/`: FastAPI backend + plain HTML/JS, no build step) wraps the CLI:
upload an image, pick the style, colours, models, rig/animation and render options, then preview
and download the render PNG, MP4, `.blend`, JSON and debug previews.

```bash
docker build -t gp-pipeline .
docker run --rm -p 8000:8000 -v gp-data:/data gp-pipeline     # open http://localhost:8000
```

The image is `python:3.13-slim-bookworm` + Mesa (EEVEE/Workbench render on the CPU, no GPU needed).
At build time `docker/warmup.py` runs stages 1-4 once with the default options, so whatever models
the defaults use are baked in and the container works offline; other models download on first use
(mount a volume on `/models` to keep them). Build args: `PRELOAD_MODELS=0` skips the warm-up,
`POSE_EXTRAS=0` skips the optional pose models in `requirements-pose.txt` when that file exists.
The CLI works in the same image:

```bash
docker run --rm -v "$PWD:/work" -w /work gp-pipeline python /app/main.py hero.png --style both --png hero_render.png
```

Without Docker: `pip install -r requirements.txt -r requirements-server.txt`, then
`uvicorn server.app:app --port 8000`.

How it works:

- **Model and method pickers come from the CLI.** `GET /api/options` reads `main.build_parser()`;
  every option declared with `choices=[...]` becomes a dropdown, and options the page doesn't already
  place (for example `--pose-model`) are added under **Models** automatically. When a `models.py`
  registry exists, its `catalog()` supplies the labels, descriptions, download sizes and whether each
  model is installed (missing ones are shown greyed out). Every other on/off flag (`store_true`)
  becomes a checkbox under **Fine tuning**; a `--no-x` flag shows as an "X" box ticked by default.
  Adding a model or switch to the pipeline needs no frontend change.
- Each job runs `main.py` in its own subprocess (bpy is one global scene per process), one job at a time.
- API: `POST /api/jobs` (multipart: `image` + option fields), `GET /api/jobs/{id}` (status, log, outputs),
  `GET /api/jobs/{id}/files/{name}`, `GET /api/jobs`, `GET /api/options`, `GET /api/health`.
- Jobs are kept in memory; their files live in `/data/jobs`. Settings (env vars): `GP_MAX_JOBS` (1),
  `GP_KEEP_JOBS` (50 newest kept), `GP_JOB_TIMEOUT` (1800 s), `GP_MAX_UPLOAD_MB` (25), `GP_DATA_DIR`.
- There is no authentication: run it on your machine or behind your own auth/proxy.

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

## 2D scenes

`scene.py` builds whole shots: a scene image split into parallax layers, any number of characters
and props placed in it, a moving camera and character animation. It lives in new modules and reuses
the character pipeline for every asset.

![scene image, estimated depth, layer bands](docs/scene_layers.jpg)

*`scene.py split`: input, depth (here the model-free `gradient` prior), and the three layers.*

![camera pan with parallax and a walking character](docs/scene_pan_walk.jpg)

*Frames 1, 16, 32, 48 of `--camera pan` with a rigged character walking along a path: the near
ground and tree slide further than the far mountains.*

| Stage | Module | Needs bpy |
|-------|--------|-----------|
| Depth: Depth Anything V2 (ONNX, small/base/large), any HF depth model, or a model-free ground-plane prior | `depth.py` | no |
| Layer separation: regions from SLIC superpixels or SAM 2.1 masks, grouped into depth bands, backdrop inpainted, each layer vectorized | `layering.py` | no |
| Scene description: items (layer / character / prop), anchor, on-screen height, depth, flip, path, animation, camera | `scene_schema.py` | no |
| Assembly + depth placement (multiplane camera) + camera motion | `scene_builder.py` | yes |
| Character animations: idle, wave, walk, run, jump, nod, cheer, dance, flap | `animations.py` | yes |

```bash
# What can be selected (depth models, segmenters, inpainters, camera motions, animations) as JSON
python scene.py models

# Scene image -> layers + scene.json + layers_preview.png (no Blender)
python scene.py split landscape.jpg --out-dir shot --layers 3 --depth-model depth-anything-v2-small --segmenter slic

# ...and in one go: add a character walking from left to right, pan the camera, render
python scene.py split landscape.jpg --out-dir shot \
    --character hero.json,x=0.2,y=0.92,h=0.35,anim=walk,to=0.7:0.92 \
    --prop rock.png,x=0.85,y=0.95,h=0.1,depth=-1 \
    --camera pan --direction right --amount 0.2 --frames 96 \
    --build shot/shot.blend --mp4 shot/shot.mp4

# Rebuild an edited scene.json, with a different camera move
python scene.py build shot/scene.json --camera dolly --direction in --amount 0.3 --mp4 shot/dolly.mp4

# Assets only, no backdrop (transparent render)
python scene.py assemble --out duo/scene.json --character a.json,x=0.3,anim=wave --character b.json,x=0.7,anim=dance,flip=1 --build duo/duo.blend
```

`--character` / `--prop` take `path[,key=value...]`: a `.json` path is a CharacterDoc, anything
else an image that goes through the character pipeline. Keys: `x`, `y` (anchor of the feet, 0..1 of
the frame), `h` (on-screen height, fraction of the frame), `depth` (world units behind the
reference plane, negative = in front), `anim`, `flip=1`, `to=U:V` (walk there over the shot),
`name`, `rig=0/1`. Characters with an animation are rigged automatically.

**Models.** Every choice is an id from `scene.py models`, so a frontend can show the same list
(each entry has `label`, `size_mb`, `license`, `note` and whether it is `available` here):

- Depth (`--depth-model`): `depth-anything-v2-small` (default, Apache-2.0, ~100 MB, runs on
  onnxruntime with no PyTorch), `-base` and `-large` (better edges, CC-BY-NC-4.0), `hf:<repo>` for any
  `transformers` depth model (needs torch), and `gradient` (no model).
- Regions (`--segmenter`): `slic` (default, no model), `sam2-tiny|small|base-plus|large` (SAM 2.1
  automatic masks through `transformers`, needs torch), `none` (pure depth bands).
- Backdrop fill (`--inpaint`): `telea` (default), `ns`, `none`.

If a model can't be loaded (not installed, no network) the stage logs a warning and falls back to
the model-free option; pass `--strict` to fail instead. ONNX weights download once into `$GP_PIPELINE_MODELS`.

**Depth placement.** The perspective camera fits the reference plane exactly. An item `d` units
behind it is scaled by `(D + d) / D` (with `D` the camera distance, set by `--lens`), so the still
frame looks exactly like the source image, and a camera move gives true parallax. `--parallax`
sets how far back the backdrop goes (in camera distances). With `fit_motion` (default) the
camera crops in just enough that a pan or pull-back never shows past the backdrop's edge.

**Camera** (`--camera`): `static`, `pan` (`left/right/up/down`, `--amount` = fraction of the frame),
`dolly` (`in/out`, moves the camera: parallax), `zoom` (`in/out`, changes the lens: no parallax),
`sway` (back-and-forth pan).

Scene limitations: layers are flat cut-outs, so a big camera move shows their edges (the
backdrop is inpainted, nearer layers are not); the walk is a front-view cycle, since characters are
drawn facing the camera; and the model-free depth prior only knows "lower is nearer".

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
the Blender tests are skipped if `bpy` isn't installed. They build and save a `.blend` but do not render;
`tests/test_export.py` reopens the saved file and checks the asset, names, rig controls and IK.

## Limitations and next steps

- Clothing parsing only knows upper / lower garments; within a garment (sleeve vs. torso) parts are
  still split by the nearest bone, so arms crossing the torso can land in the wrong part.
- MediaPipe is trained on photos; on stylised cartoons it may find no pose (`auto` then tries RTMW,
  if installed). On back views MediaPipe can swap left and right legs.
- Joint caps hide tears but can show as a small bump of colour outside the silhouette at extreme bends.
- Fills are flat k-means colours; gradients posterise. Raise `--colors` or use `--vectorizer vtracer`.
