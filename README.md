# 2D Asset Generation: image to Blender Grease Pencil character

Turn a character image into a layered, optionally rigged **Grease Pencil v3**
object, fully headless, with Blender's `bpy` pip module (no Blender UI, no addon).
The same picture can also become a rigged **3D mesh** character: see
[3D characters](#3d-characters-image-to-rigged-mesh).

**[Manual: every option](docs/MANUAL.md)** covers every CLI flag, scene command, web UI control and
selectable model, plus [how to get more resolution and detail](docs/MANUAL.md#9-getting-more-resolution-and-detail).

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
(background, clothing parsing, SAM) into `~/.u2net` (override with `U2NET_HOME`),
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
`--resolution`, `--opaque`, `--far-side`, `--keep-animation`, `--no-reference`, `--no-asset`.
Run `python main.py -h` for the full list, or see the [manual](docs/MANUAL.md).

## The exported .blend (for animators, Blender 5)

The `.blend` is one asset collection named after the character (Grease Pencil object, rig, hidden
bone-shape widgets, hidden packed reference image) with a thumbnail, so it can be dragged in from the
Asset Browser of another Blender 5 project. The rig has a `root` bone at the feet, IK/FK arms and legs
(switches `ik_arm.L/R`, `ik_leg.L/R` on the root), custom bone shapes and 2D locks; names use Blender's
`.L`/`.R` suffixes so mirroring works; the demo animation is a separate named action and the file opens
in the rest pose. Details: [manual, section 10](docs/MANUAL.md#10-the-exported-blend-for-animators).

## Web UI and Docker

A small web app (`server/`: FastAPI backend + plain HTML/JS, no build step) wraps the CLI:
upload an image, pick the style, colours, detail (working size, simplification, smoothing, smallest region, with presets), models, rig/animation and render options, then preview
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

## 3D characters (image to rigged mesh)

`main3d.py` turns the same kind of character picture into a **rigged 3D mesh** in Blender:
mesh from a 3D generative model, joints from a pose model, colours projected from the
picture, bone-heat skin weights and the animator-ready rig layout (root at the feet, IK legs
and arms with IK/FK switches, `.L`/`.R` names, unit scale, asset collection). Code: `char3d/`.

```bash
python main3d.py hero.png --out hero3d.blend --glb hero3d.glb             # Hunyuan3D-2mini turbo (GPU)
python main3d.py front.png --side side.png --back back.png \
       --mesh-model hunyuan3d-mv-turbo --out hero3d.blend                 # turnaround sheet
python main3d.py hero.png --mesh-model partcrafter --num-parts 8 --fbx hero.fbx   # separate part meshes
python main3d.py hero.png --mesh-model inflate --png hero.png --mp4 wave.mp4      # no GPU at all
python main3d.py hero.png --json-only --json hero3d.json                 # model stages only
python main3d.py --from-json hero3d.json --out hero3d.blend              # Blender stage only
python main3d.py --list-models                                           # models, VRAM, licences
```

![front.png, the no-GPU "inflate" mesh from three angles, and the demo wave](docs/char3d_inflate.jpg)

*Above: the `inflate` (no model) mesh, MediaPipe skeleton and front-only colour projection,
rendered from the front, side and back, and frames of the demo animation. It's the CPU
fallback: the GPU models give a real 3D shape with separate arms and legs.*

### Stages and models (all fit an 8 GB card, one model on the GPU at a time)

| Stage | Choices (`--flag`) | VRAM | Licence |
|---|---|---|---|
| Cut-out | same as 2D: IS-Net anime, BiRefNet... (`--bg-model`) | CPU | MIT / Apache |
| Joints (`--skeleton-model`) | **SAM 3D Body** (3D joints, hands, feet) | ~5 GB | SAM License (commercial OK, gated) |
| | RTMW, MediaPipe (2D; depth from the mesh), template | CPU | Apache |
| Mesh (`--mesh-model`) | **Hunyuan3D-2mini turbo** (default), Hunyuan3D-2mini | ~6 GB | Tencent Hunyuan Community (not EU/UK/KR) |
| | Hunyuan3D-2mv turbo (front + side/back) | ~7.5 GB | same |
| | PartCrafter (separate parts, no colours) | ~8 GB | MIT |
| | TripoSR (fast, rough) | ~6 GB | MIT |
| | SAM 3D Body body mesh (human body, no clothes) | ~5 GB | SAM License |
| | inflate (silhouette balloon, no model) | CPU | - |
| Colours (`--texture`) | project the front (and side/back) picture; unseen surface filled from the ink-free colours around it | CPU | - |
| Skin (`--skinning`) | Blender bone heat, distance weights for anything it misses | CPU | - |

Left out because they don't fit 8 GB: SAM 3D Objects (32 GB), TRELLIS / TRELLIS.2 (16-24 GB),
Hunyuan3D-Paint texturing (16 GB together with the shape model). PartCrafter's own background
remover (RMBG-1.4) is non-commercial, so we feed it our cut-out instead; its optional Gemini
part counter isn't used (the part count comes from the pose: head, torso, arms, legs, shoes).

How the pieces fit:

* **8 GB budget**: fp16 weights, each model is loaded, run, deleted and the CUDA cache emptied
  before the next (`char3d/gpu.py` logs the peak). `--octree 256` (default) keeps Hunyuan's
  surface extraction small; `--offload` moves idle sub-models to the CPU if a card still runs out.
* **SAM 3D Body on drawings**: its own person detector is photo-trained, so we skip it and
  prompt the model with the box and mask from our cut-out. Its 3D joints are mapped onto the
  generated mesh and used to choose the right surface along each ray (a hand in front of the belly).
* **Orientation**: every model has its own axis convention, so the pipeline tries all 24
  axis-aligned rotations and keeps the one whose front silhouette matches the picture (with the
  model's documented convention winning ties, and the feet deciding front vs back).
* **Joints inside the mesh**: a 2D keypoint fixes X/Z; the depth is the middle of the mesh's
  inside interval along that ray.
* The intermediate `character.json` + `.npz` meshes can be edited (move a joint) and rebuilt
  with `--from-json`, and the model stages can run on another machine than Blender.

### Install (GPU)

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt -r requirements-3d.txt
pip install --no-deps git+https://github.com/Tencent/Hunyuan3D-2.git
git clone https://github.com/wgsxm/PartCrafter && export PARTCRAFTER_ROOT=$PWD/PartCrafter
git clone https://github.com/VAST-AI-Research/TripoSR && export TRIPOSR_ROOT=$PWD/TripoSR
git clone https://github.com/facebookresearch/sam-3d-body && export SAM3D_BODY_ROOT=$PWD/sam-3d-body
export HF_TOKEN=hf_...   # after requesting access on huggingface.co/facebook/sam-3d-body-dinov3
```

Nothing has to be compiled: `char3d/shims/` stands in for `torch_cluster`, `torchmcubes` and
`pymeshlab`, which the model repos import but our inference path doesn't need (or does on the CPU).

**Docker with the GPU (Windows: Docker Desktop + WSL 2 + a current NVIDIA driver):**

```bash
docker compose -f docker-compose.gpu.yml up --build      # http://localhost:8000, "3D mesh" tab
```

`Dockerfile.gpu` installs PyTorch (CUDA 12.8), the 3D requirements and the model repos; weights
download on first use into the `models` volume (keep it). Set `HF_TOKEN` for SAM 3D Body.
The web UI has a **2D / 3D** switch; the 3D tab lists every mesh / skeleton model with its VRAM
and licence, greys out what isn't installed, takes optional side and back pictures, and returns
the render, the `.blend`, a rigged GLB/FBX, the raw mesh GLB and the JSON.

### Status

The CPU path (inflate mesh, template / MediaPipe joints, projection, rig, IK, weights, `.blend`,
GLB/FBX export, renders) is covered by `tests/test_char3d.py`. The GPU models are **not yet run
on real hardware**: their wrappers are written against each repo's current inference code and
import cleanly with the pinned versions, but the weights and a CUDA GPU weren't available where
this was built. Expect to tune the first runs (orientation priors, VRAM settings).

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
