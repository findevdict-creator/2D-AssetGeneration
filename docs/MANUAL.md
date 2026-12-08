# Manual: every option

This manual covers every option of the pipeline: the character CLI (`main.py`), the scene CLI
(`scene.py`), the web UI (`server/`), every selectable model per stage, and the environment
variables. The last section explains how to get more resolution and detail out of the generated
Grease Pencil objects.

Defaults below are read from the code (`main.py`, `models.py`, `pipeline.py`, `scene.py`,
`layering.py`, `depth.py`, `scene_schema.py`, `server/app.py`). `python main.py -h`,
`python main.py --list-models` and `python scene.py models` print the same information live.

Contents

1. [How the options map to the pipeline](#1-how-the-options-map-to-the-pipeline)
2. [Character CLI: `main.py`](#2-character-cli-mainpy)
3. [Models per stage (character)](#3-models-per-stage-character)
4. [Scene CLI: `scene.py`](#4-scene-cli-scenepy)
5. [Models per stage (scene)](#5-models-per-stage-scene)
6. [Web UI](#6-web-ui)
7. [Environment variables and Docker build args](#7-environment-variables-and-docker-build-args)
8. [Recipes](#8-recipes)
9. [Getting more resolution and detail](#9-getting-more-resolution-and-detail)
10. [The exported .blend (for animators)](#10-the-exported-blend-for-animators)

---

## 1. How the options map to the pipeline

| Stage | What happens | Options that control it |
|-------|--------------|-------------------------|
| 1 Preprocess | load, downscale, background removal, defringe, denoise, crop | `--max-size`, `--bg`, `--bg-model`, `--no-defringe`, `--no-denoise` |
| 2 Analyze | pose keypoints, body-part labels | `--no-parts`, `--pose-model`, `--parts-model` |
| 3 Vectorize | line strokes, base fills, joint caps, colour fills | `--style`, `--line-method`, `--line-width`, `--line-color`, `--no-outline`, `--canny`, `--epsilon`, `--smooth`, `--colors`, `--min-area`, `--vectorizer`, `--no-base-fill`, `--no-joint-caps` |
| 4 JSON | `CharacterDoc` (pixel coordinates) | `--json`, `--json-only`, `--from-json`, `--preview`, `--parts-preview` |
| 5 Build | Grease Pencil object in Blender | `--name`, `--height` |
| 6 Rig | armature, skinning, demo animation | `--rig`, `--animate`, `--skinning` |
| 7 Output | camera, render, save | `--engine`, `--resolution`, `--opaque`, `--out`, `--png`, `--mp4` |

All geometry is in **pixels of the preprocessed image** until stage 5, which maps the doc's
pixel height onto `--height` Blender units. That is why the image size from stage 1 decides how
much detail the Grease Pencil object can hold (see section 9).

---

## 2. Character CLI: `main.py`

```
python main.py [input] [options]
```

### Input

| Option | Default | What it does |
|--------|---------|--------------|
| `input` (positional) | none | Image to convert: png, jpg, webp, bmp, tif... 16-bit images are scaled to 8-bit. Required unless `--from-json` is given. |
| `--from-json PATH` | none | Skip stages 1 to 4 and build from an existing `CharacterDoc` JSON (for example one you edited by hand). Analysis and vectorize options are then ignored. |

### Output

| Option | Default | What it does |
|--------|---------|--------------|
| `--out PATH` | `<input name>.blend` in the current folder, if no other output is asked for | Save the `.blend` file. |
| `--json PATH` | off | Write the intermediate `CharacterDoc` JSON. |
| `--preview PATH` | off | OpenCV raster drawing of the doc (no Blender). Fast way to tune stages 1 to 4. |
| `--parts-preview PATH` | off | Debug PNG with every body part in its own colour. |
| `--png PATH` | off | Render a still PNG with Blender. |
| `--mp4 PATH` | off | Render the animation to MP4. Implies `--animate` and so `--rig`. |
| `--json-only` | off | Stop after stage 4. `bpy` is never imported, so this works without Blender installed. |
| `--list-models` | off | Print every selectable model per stage as JSON (id, label, description, download size, source, whether it is installed) and exit. |

If none of `--out`, `--png`, `--mp4` or `--json-only` is given, `--out` defaults to the input's
name with `.blend` in the current folder.

### Analysis (stages 1 and 2)

| Option | Default | Choices / range | What it does |
|--------|---------|-----------------|--------------|
| `--style` | `lineart` | `lineart`, `fill`, `both` | `lineart`: ink strokes only. `fill`: flat colour regions only. `both`: fills with lines on top. The web UI defaults to `both`. |
| `--no-parts` | off | flag | One `body` layer group, no pose model, no rig parts. Faster; use it for props and non-humanoid objects. |
| `--bg` | `auto` | `auto`, `alpha`, `rembg`, `threshold`, `none` | Background removal method. `auto`: the image's own alpha if it has a real one (1% to 99% transparent), else the `--bg-model`, else the border-colour threshold. `alpha`: use the alpha if real, else threshold. `rembg`: always the model, fail if it can't load. `threshold`: pixels close (Lab distance 28) to the median border colour, connected to the border, are background; good for flat white or studio backgrounds. `none`: keep the whole image. |
| `--bg-model` | `isnet-anime` | see [3.1](#31-background-removal---bg-model) | rembg model used when `--bg` resolves to the model. |
| `--pose-model` | `auto` | see [3.2](#32-pose---pose-model) | Keypoint model for the part split and the rig. |
| `--parts-model` | `cloth` | see [3.3](#33-body-part-segmentation---parts-model) | How pixels are assigned to body parts. |
| `--max-size` | `1024` | integer px | Longest image side after resizing. Only **downscales**: an image smaller than this is kept at its own size. Every pixel-based option below is measured at this size. Main lever for detail (section 9). |
| `--no-denoise` | off | flag | Skip the edge-preserving bilateral filter (d=7, sigmaColor 40, sigmaSpace 7). Denoising flattens JPEG noise and texture so k-means gets cleaner regions; turn it off for clean digital art with fine texture you want to keep. |
| `--no-defringe` | off | flag | Keep the anti-aliased edge pixels (2 px band). By default they take the nearest inner colour so no light specks or slivers appear along the silhouette. |

### Vectorize (stage 3)

| Option | Default | Range | What it does | Trade-off |
|--------|---------|-------|--------------|-----------|
| `--line-method` | `xdog` | see [3.4](#34-line-extraction---line-method) | How ink lines are found. | |
| `--line-width` | `2.0` | px (float) | Line width in **source pixels**. For `xdog`, `dark` and `informative` the width of each stroke is measured from the image and clipped to 1 px .. 4 x this value; for `canny` every line gets exactly this width. The outline uses 1.5 x this width. | Because it is in pixels of the preprocessed image, the same value looks thinner when `--max-size` is larger. |
| `--line-color` | `fixed` | `fixed`, `sample` | `fixed`: dark ink (0.06, 0.05, 0.05). `sample`: each stroke takes the median colour under it, darkened to 60%. | `sample` suits coloured line art. |
| `--no-outline` | off | flag | Skip the silhouette outline stroke (traced from the alpha mask). | |
| `--canny LOW HIGH` | `50 150` | 0-255 | Canny hysteresis thresholds. Only used by `--line-method canny`. | Lower values = more, noisier edges. |
| `--epsilon` | `1.0` | px (float) | Douglas-Peucker simplification tolerance for lines and base fills; colour fills use 1.5 x this value. A point is dropped if the polyline stays within this distance of it. `0` disables simplification. | Lower = more points, more faithful curves, bigger files. |
| `--smooth` | `1` | integer >= 0 | Chaikin corner-cutting iterations after simplification. Each iteration roughly doubles the point count and rounds corners. Applies to lines and k-means fills (not to vtracer fills or base fills). | Higher = rounder, softer shapes; sharp corners get cut. |
| `--colors` | `12` | integer | Palette size for the fills (k-means in Lab, or vtracer's `max_colors`). The web UI defaults to 8. | More colours = more shading steps, more fill strokes. |
| `--min-area` | `30.0` | px² | Fill regions smaller than this are dropped (also used for base fills and vtracer). | Lower keeps small details (eye highlights, buttons) but adds specks. Area scales with the square of the image size. |
| `--vectorizer` | `builtin` | see [3.5](#35-fills---vectorizer) | Fill vectorizer. | |
| `--no-base-fill` | off | flag | No flat underlay per part in its main colour. Gaps between fill regions then show the background. | |
| `--no-joint-caps` | off | flag | No extra fill behind each joint (on the `caps` layer). Bent limbs can then show a gap. | |

Fixed internal values (not options): lines shorter than 8 px are dropped; XDoG's blur sigma
scales with the image (about 1 px at 512, 1.6 px at 1024, clamped 0.8 to 2.5); the learned line
model runs at a long side of 768 px and its output is resized to the working size; vtracer runs in
polygon mode with `filter_speckle=4`; base fills grow each part mask by 2 px.

### Blender (stages 5 to 7)

| Option | Default | Choices / range | What it does |
|--------|---------|-----------------|--------------|
| `--name` | `Character` | text | Name of the asset collection and prefix of the objects (`<name>`, `<name>_rig`, `<name>_reference`), data blocks and materials. |
| `--height` | `2.0` | metres (Blender units, metric scene) | Character height in the scene. The character stands on Z=0 (origin at the feet), centred on X=0, facing -Y. Scale only; it does not add detail. |
| `--rig` | off | flag | Build an armature from the pose keypoints: deform bones `head, torso, upper_arm.L/R, forearm.L/R, thigh.L/R, shin.L/R` under a `root` bone, IK/FK arms and legs, custom bone shapes and 2D locks (see [10](#10-the-exported-blend-for-animators)); vertex groups and a Grease Pencil armature modifier. With no pose found it is `root` + one `body` bone. |
| `--animate` | off | flag | Add the demo wave animation as its own action `<name>_demo_wave`. Implies `--rig`. |
| `--keep-animation` | off | flag | Save the `.blend` with the demo action assigned. By default it is kept (fake user) but unassigned, so the file opens in the rest pose. |
| `--far-side` | `none` | `none`, `left`, `right` | Draw the character's left or right arm and leg behind the torso and the near limbs (side and three-quarter views). |
| `--no-reference` | off | flag | Leave out the hidden reference image (the packed source image behind the character). |
| `--no-asset` | off | flag | Don't mark the character collection as an Asset Library asset. |
| `--skinning` | `smooth` | `smooth`, `rigid` | See [3.6](#36-rig-skinning---skinning). |
| `--engine` | `eevee` | `eevee`, `workbench`, `cycles` | Render engine. EEVEE is the default and renders on the CPU through Mesa. Workbench is the fastest. Cycles is slowest and adds nothing for flat 2D. |
| `--resolution` | `1024` | px | Long side of the **render** (PNG / MP4). The other side follows the character's aspect, rounded to even numbers. Does not change the Grease Pencil object. |
| `--opaque` | off | flag | White background instead of a transparent PNG. MP4 is always opaque. |

### Misc

| Option | What it does |
|--------|--------------|
| `-v`, `--verbose` | Debug logging. |
| `-h`, `--help` | Full list with every model's description. |

---

## 3. Models per stage (character)

Model weights download on first use. MediaPipe `.task` files and the Informative Drawings line
model go to `~/.cache/gp_pipeline` (`GP_PIPELINE_MODELS`), rembg models (background, clothing,
SAM) to `~/.u2net` (`U2NET_HOME`; `/models/u2net` in Docker), RTMW/RTMPose to `~/.cache/rtmlib`.
A model whose Python packages are missing is shown as "not installed" in the UI and in
`--list-models`.

### 3.1 Background removal (`--bg-model`)

Used when `--bg` is `rembg`, or `auto` on an image without a real alpha. Needs `rembg` and `onnxruntime`.

| id | Download | Best for | Trade-off |
|----|----------|----------|-----------|
| `isnet-anime` **(default)** | 176 MB | Drawn / anime / cartoon characters. Clean edges, fast. | Can miss parts of photos. |
| `birefnet-general` | 973 MB | Sharpest edges and fine hair, any image type. | Slow on CPU (~25 s). |
| `birefnet-general-lite` | 224 MB | Smaller BiRefNet. | Still slow on CPU (~15 s). |
| `birefnet-portrait` | 973 MB | Photos of people. | Slow. |
| `isnet-general-use` | 179 MB | General purpose, fast. | Less clean than anime model on drawings. |
| `u2net` | 176 MB | The original rembg default. | Often leaves a light halo on drawings. |
| `u2net_human_seg` | 176 MB | People in photos. | |

### 3.2 Pose (`--pose-model`)

Gives the keypoints for the part split and the rig. Ignored with `--no-parts`.

| id | Download | Notes |
|----|----------|-------|
| `auto` **(default)** | 9 MB (+220 MB if RTMW is used) | MediaPipe full; if it finds no pose, RTMW (when installed). |
| `mediapipe-full` | 9 MB | Photo-trained, 33 keypoints. Works on many clean cartoons. Can swap left/right legs on back views. |
| `mediapipe-heavy` | 30 MB | Larger MediaPipe, a bit more robust. |
| `mediapipe-lite` | 6 MB | Smallest, fastest. |
| `rtmw` | 220 MB | RTMW-x whole body, 133 keypoints incl. hands and feet; trained on 14 datasets including Human-Art (cartoons, paintings). Best for stylised art. Needs `pip install --no-deps -r requirements-pose.txt`. The person box comes from the alpha mask. |
| `rtmpose` | 50 MB | RTMPose-m, 17 body keypoints, fast. Same install as RTMW. |
| `none` | none | No pose: one `body` part and a one-bone rig. |

### 3.3 Body-part segmentation (`--parts-model`)

| id | Download | Notes |
|----|----------|-------|
| `cloth` **(default)** | 176 MB | U²-Net clothing parsing (upper / lower garment) puts the top-to-trousers border on the real hem; inside each garment, nearest bone. Falls back to `geometric` if it can't load. |
| `geometric` | none | Each pixel goes to the nearest bone. No model, always works. |
| `sam` | 118 MB | Segment Anything (ViT-B, quantised) prompted with each bone's keypoints, blended with bone distance. Snaps borders to drawn edges, but on one-piece outfits borders can wander. ~10 s on CPU. Experimental. |

### 3.4 Line extraction (`--line-method`)

| id | Model | Notes |
|----|-------|-------|
| `xdog` **(default)** | none | Extended difference of Gaussians: one clean centre line per ink stroke, keeps line widths. Best default for cartoons. |
| `dark` | none | Adaptive threshold of dark pixels. For black-ink line art. |
| `canny` | none | Edges of every colour change; works on photos. Gives two lines per drawn ink line and uses a fixed width. Tuned with `--canny`. |
| `informative` | 17 MB (`onnxruntime`) | Learned line-art model (Informative Drawings, Chan et al. 2022, anime style) that redraws the image as clean line art before tracing. Runs at 768 px long side. |

### 3.5 Fills (`--vectorizer`)

Only used with `--style fill` or `both`.

| id | Notes |
|----|-------|
| `builtin` **(default)** | k-means colour quantisation in Lab (`--colors` clusters), one polygon per connected region, simplified with 1.5 x `--epsilon` and smoothed with `--smooth`. |
| `vtracer` | vtracer (needs the `vtracer` package), stacked polygons per part, `--colors` as `max_colors`. More colours and smoother gradients; ignores `--epsilon` / `--smooth`. |

### 3.6 Rig skinning (`--skinning`)

| id | Notes |
|----|-------|
| `smooth` **(default)** | Points near a joint are shared 50/50 between the two bones, fading out over 35% of the child bone's length, so bends stretch instead of tearing. |
| `rigid` | Every part follows exactly one bone (classic cut-out look). |

---

## 4. Scene CLI: `scene.py`

```
python scene.py [-v] {models,split,build,assemble} ...
```

### `scene.py models`

Prints JSON with the depth models, segmenters, inpainters, camera motions, item kinds and
animations, each with label, size, licence, note and whether it is available here.

### `scene.py split IMAGE --out-dir DIR [options]`

Splits a scene image into depth layers, writes one `CharacterDoc` JSON per layer, `scene.json`
and `layers_preview.png`. Optionally builds it straight away.

| Option | Default | What it does |
|--------|---------|--------------|
| `image` | required | Scene image. |
| `--out-dir` | required | Output folder. |
| `--layers` | `3` | Number of depth bands (layers). |
| `--depth-model` | `depth-anything-v2-small` | See [5.1](#51-depth---depth-model). |
| `--segmenter` | `slic` | `slic`, `sam2-tiny`, `sam2-small`, `sam2-base-plus`, `sam2-large`, `none`. See [5.2](#52-regions---segmenter). |
| `--inpaint` | `telea` | `telea`, `ns`, `none`. See [5.3](#53-backdrop-fill---inpaint). |
| `--style` | `fill` | `fill`, `both`, `lineart` per layer. With lines, scene layers use Canny lines at 2 px. |
| `--colors` | `12` | Fill palette size per layer. |
| `--min-area` | `40.0` | px². Smallest kept fill region. |
| `--epsilon` | `1.2` | px. Simplification tolerance. Scene layers use no Chaikin smoothing (it would round the frame-sized fills). |
| `--outline` | off | Ink outline around each non-backdrop layer. |
| `--parallax` | `1.0` | How far back the backdrop sits, in multiples of the camera distance. Larger = stronger parallax. |
| `--max-size` | `1600` | Long side of the working image (px). Same role as in `main.py`. |
| `--strict` | off | Fail instead of falling back to the model-free option when a model can't load. |

Internal: SLIC uses 600 superpixels; inpainting runs at a long side of 640 px.

### `scene.py build SCENE.json [options]`

Builds any `scene.json` (from `split`, `assemble`, or hand-written) into a `.blend`, PNG or MP4.

| Option | Default | What it does |
|--------|---------|--------------|
| `scene` | required | Path to `scene.json`. |
| `--out` | next to the scene, `.blend` suffix (only if no `--png`/`--mp4`) | Output `.blend`. |

### `scene.py assemble --out SCENE.json [options]`

Combines characters and props into a scene with no backdrop (transparent render).

| Option | Default | What it does |
|--------|---------|--------------|
| `--out` | required | `scene.json` to write. |
| `--aspect` | `16:9` | Frame aspect `W:H`; the frame is 1920 px wide. |

At least one `--character` or `--prop` is required.

### Options shared by `split`, `build` and `assemble`

Scene options (override what is in `scene.json`):

| Option | Default | What it does |
|--------|---------|--------------|
| `--character SPEC` | none, repeatable | Add a character (see SPEC below). |
| `--prop SPEC` | none, repeatable | Add a prop (same SPEC, never rigged unless `rig=1`). |
| `--camera` | scene's value (`static`) | `static`, `pan`, `dolly`, `zoom`, `sway`. |
| `--direction` | scene's value (`right`) | `left`, `right`, `up`, `down` (pan, sway); `in`, `out` (dolly, zoom). Picking `dolly`/`zoom` without `in`/`out` sets `in`. |
| `--amount` | scene's value (`0.15`) | pan/sway: fraction of the frame; dolly: fraction of the camera distance; zoom: lens factor - 1. |
| `--lens` | scene's value (`50` mm) | Camera lens on a 36 mm sensor. Longer = camera further away = flatter parallax. |
| `--frames` | scene's value (`96`) | Shot length in frames. |
| `--fps` | scene's value (`24`) | Frame rate. |

Blender output:

| Option | Default | What it does |
|--------|---------|--------------|
| `--build PATH` (alias `--blend`) | off | Build the scene and save this `.blend`. |
| `--png PATH` | off | Render the first frame. |
| `--mp4 PATH` | off | Render the shot. |
| `--engine` | `eevee` | `eevee`, `workbench`, `cycles`. |
| `--resolution` | `1280` | Long side of the render in px; the other side follows the frame aspect. |

### Item SPEC (`--character` / `--prop`)

`path[,key=value,...]`. A path ending in `.json` is a `CharacterDoc`; anything else is an image
that goes through the character pipeline with `style=both` and the other `pipeline.Options` defaults
(set `pipeline` overrides per item in `scene.json`, for example `"pipeline": {"max_size": 2048, "epsilon": 0.6}`).

| Key | Default | Meaning |
|-----|---------|---------|
| `x` | `0.5` | Horizontal anchor of the feet, 0..1 of the frame. |
| `y` | `0.95` | Vertical anchor of the feet, 0..1 (down). |
| `h` | `0.45` | On-screen height as a fraction of the frame height (stays the same at any depth). |
| `depth` | `0` | World units behind the reference plane; negative = in front. |
| `anim` | `none` | Animation id, see [5.4](#54-character-animations-anim). |
| `flip` | `0` | `1` mirrors horizontally. |
| `to` | none | `U:V`: walk from the anchor to this anchor over the shot. |
| `name` | file stem | Item name; must be unique. |
| `kind` | `character` / `prop` | Override the kind. |
| `rig` | auto | `1` / `0`. Auto: characters with an animation are rigged. |

### `scene.json` fields

`frame` ([1920, 1080], sets the aspect), `world_height` (10 units), `fps` (24), `frames` (96),
`camera.lens` (50), `camera.fit_motion` (true: crop in so the motion never shows past the
backdrop edge), `camera.motion.{type, direction, amount, cycles}` (`cycles` = sway repeats, 1),
and `items[]` with `name, kind, doc|image, pipeline, anchor, height, depth, flip, rig, animation,
animation_params, path[{frame, anchor}]` (frame `-1` = last frame).

---

## 5. Models per stage (scene)

### 5.1 Depth (`--depth-model`)

| id | Size | Licence | Notes |
|----|------|---------|-------|
| `depth-anything-v2-small` **(default)** | 99 MB | Apache-2.0 | onnxruntime, no PyTorch. Fast on CPU. |
| `depth-anything-v2-base` | 390 MB | CC-BY-NC-4.0 | Sharper edges; non-commercial. |
| `depth-anything-v2-large` | 1340 MB | CC-BY-NC-4.0 | Best quality, slow on CPU; non-commercial. |
| `hf:<repo>` | varies | varies | Any Hugging Face `depth-estimation` model through `transformers` (needs torch), e.g. `hf:depth-anything/Depth-Anything-V2-Large-hf`, `hf:apple/DepthPro-hf`. Uses a GPU when present. |
| `gradient` | none | | Ground-plane prior: bottom of the picture is near, top is far. Instant. Fallback when a model can't load. |

### 5.2 Regions (`--segmenter`)

| id | Size | Notes |
|----|------|-------|
| `slic` **(default)** | none | SLIC superpixels (600), follows colour edges. Fast. |
| `sam2-tiny` | 156 MB | SAM 2.1 automatic masks; object-accurate boundaries. Needs torch + transformers. |
| `sam2-small` | 184 MB | |
| `sam2-base-plus` | 323 MB | |
| `sam2-large` | 898 MB | Best masks, slow without a GPU. |
| `none` | none | Pure depth bands, no region snapping. |

### 5.3 Backdrop fill (`--inpaint`)

| id | Notes |
|----|-------|
| `telea` **(default)** | OpenCV Telea, fast diffusion fill. |
| `ns` | OpenCV Navier-Stokes, smoother on large holes. |
| `none` | The backdrop keeps holes where nearer layers were. |

### 5.4 Character animations (`anim=`)

| id | Cycle (frames) | What it does |
|----|----------------|--------------|
| `none` | | Static pose. |
| `idle` | 48 | Breathing and a gentle sway. |
| `wave` | 24 | Raises one arm and waves. |
| `walk` | 24 | Walk cycle; pair it with `to=` to move across the shot. |
| `run` | 14 | Run cycle. |
| `jump` | 36 | Crouch, jump and land. |
| `nod` | 24 | Nods the head. |
| `cheer` | 20 | Both arms up, pumping. |
| `dance` | 32 | Side-to-side dance. |
| `flap` | 48 | The original demo wave (both arms flap, head tilts). |

### 5.5 Camera motions (`--camera`)

`static`; `pan` (left/right/up/down, amount = fraction of frame); `dolly` (in/out, moves the
camera: parallax); `zoom` (in/out, changes the lens: no parallax); `sway` (back-and-forth pan).

---

## 6. Web UI

Start it with Docker (`docker run --rm -p 8000:8000 -v gp-data:/data gp-pipeline`) or
`uvicorn server.app:app --port 8000`, then open http://localhost:8000. Each job runs `main.py`
in a subprocess, so every control below maps to a CLI option.

| Section | Control | CLI option | UI default | Range in the UI |
|---------|---------|-----------|------------|-----------------|
| (top) | Image drop zone | `input` | | png, jpg, jpeg, webp, bmp, tif, tiff; max 25 MB |
| Drawing | Style | `--style` | **Fills and lines** (`both`) | lineart / fill / both |
| Drawing | Colors | `--colors` | **8** | slider 2 to 32 |
| Drawing | Line method | `--line-method` | XDoG | all of 3.4 |
| Drawing | Line colour | `--line-color` | Fixed dark ink | fixed / sample |
| Drawing | Line width (px) | `--line-width` | 2 | 0.5 to 20, step 0.5 (API: 0.1 to 20) |
| Detail | Preset | sets the fields below plus Line width and Colors | Default | Default (1024 / 1 / 1 / 30, width 2, 8 colours), High detail (2048 / 0.5 / 2 / 60, width 4, 20 colours), Light and fast (768 / 1.5 / 1 / 20, width 1.5, 8 colours); editing a field switches to Custom |
| Detail | Working size (long side, px) | `--max-size` | 1024 | 256 to 4096 |
| Detail | Simplification (epsilon, px) | `--epsilon` | 1 | 0 to 5 |
| Detail | Smoothing passes | `--smooth` | 1 | 0 to 4 |
| Detail | Smallest fill region (px²) | `--min-area` | 30 | 0 to 5000 |
| Models | Background removal method | `--bg` | Auto | all of `--bg` |
| Models | Fill vectorizer | `--vectorizer` | Built-in | builtin / vtracer |
| Models | Background removal model | `--bg-model` | IS-Net anime | all of 3.1 |
| Models | Pose model | `--pose-model` | Auto | all of 3.2 |
| Models | Body part segmentation | `--parts-model` | Clothing parsing | all of 3.3 |
| Models | Rig skinning | `--skinning` | Smooth joints | smooth / rigid |
| Cut-out | Split into body parts (pose) | `--no-parts` when unticked | ticked | |
| Cut-out | Rig with an armature | `--rig` | unticked | |
| Cut-out | Render demo wave animation (MP4) | `--mp4` (implies rig) | unticked | ticking it ticks Rig |
| Render | Render a PNG | `--png` | ticked | |
| Render | Engine | `--engine` | EEVEE | eevee / workbench / cycles |
| Render | Resolution (long side) | `--resolution` | 1024 | 128 to 4096, step 64 |
| Render | White background | `--opaque` | unticked | |
| Render | Preview only (skip Blender) | `--json-only` | unticked | disables rig, animation, PNG, resolution, white background |
| Fine tuning | Denoise | `--no-denoise` when unticked | ticked | |
| Fine tuning | Defringe | `--no-defringe` when unticked | ticked | |
| Fine tuning | Outline | `--no-outline` when unticked | ticked | |
| Fine tuning | Base fill | `--no-base-fill` when unticked | ticked | |
| Fine tuning | Joint caps | `--no-joint-caps` when unticked | ticked | |
| Models | Far side | `--far-side` | none | none / left / right |
| Fine tuning | Keep animation | `--keep-animation` | unticked | |
| Fine tuning | Reference | `--no-reference` when unticked | ticked | |
| Fine tuning | Asset | `--no-asset` when unticked | ticked | |

The **Models** and **Fine tuning** sections are generated from `main.py`'s parser
(`GET /api/options`): any option with `choices` becomes a dropdown (models not installed are greyed
out, with their description and download size underneath) and any on/off flag becomes a checkbox.
Adding a model to `models.py` needs no frontend change.

Not in the UI (CLI only): `--canny`,
`--height`, `--name`, `--from-json`, and the whole `scene.py`. Every job always writes
`character.json` and `preview.png`, plus `parts.png` when parts are on.

Outputs shown per job: Blender render (`render.png`), Demo animation (`animation.mp4`),
Vector preview (`preview.png`), Body parts (`parts.png`), Blender file (`character.blend`),
Intermediate JSON (`character.json`). The log is under "Log"; recent jobs are listed below and can be reopened.

HTTP API: `POST /api/jobs` (multipart: `image` plus the field names above, such as `style`,
`colors`, `line_width`, `max_size`, `epsilon`, `smooth`, `min_area`, `resolution`, `parts`, `rig`, `animate`, `render`, `opaque`, `json_only`,
any model `dest` such as `bg_model`, and any flag `dest` such as `no_outline`),
`GET /api/jobs/{id}`, `GET /api/jobs/{id}/files/{name}[?download=true]`, `GET /api/jobs/{id}/input`,
`GET /api/jobs`, `GET /api/options`, `GET /api/health`.

---

## 7. Environment variables and Docker build args

| Variable | Default | Used by | Meaning |
|----------|---------|---------|---------|
| `GP_PIPELINE_MODELS` | `~/.cache/gp_pipeline` (`/models/gp_pipeline` in Docker) | pipeline, scene | MediaPipe, Informative Drawings and depth ONNX weights. |
| `U2NET_HOME` | `~/.u2net` (`/models/u2net` in Docker) | pipeline | rembg weights (background, cloth, SAM). |
| `GP_DATA_DIR` | `out/server` (`/data` in Docker) | server | Where job folders live. |
| `GP_MAX_JOBS` | `1` | server | Jobs run at the same time. A render already uses every core. |
| `GP_KEEP_JOBS` | `50` | server | Finished jobs kept; older ones are deleted. |
| `GP_JOB_TIMEOUT` | `1800` | server | Seconds before a job is killed. |
| `GP_MAX_UPLOAD_MB` | `25` | server | Upload size limit. |

Docker build args: `PRELOAD_MODELS=1` (bake the default models at build time; `0` skips the warm-up)
and `POSE_EXTRAS=1` (install RTMW/RTMPose; `0` skips them). Mount a volume on `/models` to keep
downloaded weights.

---

## 8. Recipes

```bash
# Cartoon, best quality defaults, fills + lines, PNG and .blend
python main.py hero.png --style both --png hero_render.png --out hero.blend

# Stylised art where MediaPipe finds no pose
python main.py hero.png --style both --pose-model rtmw --out hero.blend

# Photo of a person
python main.py person.jpg --style both --bg-model birefnet-portrait --line-method canny --out person.blend

# Black-ink sketch, lines only
python main.py sketch.png --style lineart --line-method dark --bg threshold --out sketch.blend

# Prop or non-humanoid object
python main.py chair.png --style both --no-parts --out chair.blend

# Tune stages 1-4 quickly without Blender
python main.py hero.png --style both --json-only --preview prev.png --parts-preview parts.png

# High detail (see section 9)
python main.py hero_4k.png --style both --max-size 2048 --epsilon 0.5 --line-width 4 \
    --colors 20 --min-area 60 --vectorizer vtracer --resolution 2048 --png hero.png --out hero.blend
```

---

## 9. Getting more resolution and detail

A Grease Pencil object is vector data, so it has no pixel resolution of its own. What looks like
"low resolution" comes from four things: how many pixels the pipeline traced, how many points each
stroke keeps, how many colour regions the fills have, and the size of the render. Each has options.

Measured on the synthetic test character (`--style both --no-parts --bg threshold`):

| Setting | Working size | Strokes | Points |
|---------|-------------|---------|--------|
| 240x360 input, defaults | 221x341 | 30 | 631 |
| 960x1440 input, `--max-size 512` | 318x486 | 77 | 1,625 |
| 960x1440 input, defaults (`--max-size 1024`) | 637x972 | 149 | 6,742 |
| 960x1440 input, `--max-size 1440` | 896x1368 | 579 | 13,904 |
| defaults + `--epsilon 2` | 637x972 | 144 | 3,016 |
| defaults + `--epsilon 0.5` | 637x972 | 149 | 11,195 |
| defaults + `--epsilon 0.5 --smooth 2` | 637x972 | 149 | 21,661 |
| defaults + `--colors 24 --min-area 8` | 637x972 | 1,065 | 16,388 |

### 9.1 Trace more pixels: input size and `--max-size`

This is the biggest lever. Everything is traced at the working size, which is
`min(input long side, --max-size)` (default 1024; scenes 1600). The pipeline **never upscales**, so
a 400 px input stays 400 px however high `--max-size` is.

- Give it a big input. If the source is small, upscale it **before** the pipeline with an
  AI upscaler made for drawings (for example Real-ESRGAN `realesrgan-x4plus-anime`, or waifu2x), not
  a plain resize, which only adds blur. Then raise `--max-size` to match (2048 is a good ceiling;
  above that rembg, pose and k-means get slow and the extra pixels mostly add noise).
- When you raise `--max-size`, scale the pixel-based options with it, because they are measured in
  working pixels. Going from 1024 to 2048 (2x):
  - `--line-width`: 2 -> 4, or the lines look half as thick (for `xdog`/`dark`/`informative` the
    width is measured per stroke but capped at 4 x this value);
  - `--min-area`: 30 -> 120 (area grows with the square), or you get many tiny specks;
  - `--epsilon`: keep 1.0 for the same curve fidelity relative to the shape (it already gets
    twice as precise in world units), or lower it for even more.
- `--line-method informative` always runs its model at 768 px and resizes the result, so it gains
  less from a larger `--max-size` than `xdog` does.

### 9.2 Keep more points per stroke: `--epsilon` and `--smooth`

- `--epsilon` (default 1.0 px) is the simplification tolerance. 0.5 keeps about 1.7x the points and
  follows curves more closely; 0 turns simplification off (very heavy, also keeps pixel stair-steps).
  Fills use 1.5 x this value.
- `--smooth` (default 1) adds Chaikin smoothing: rounder curves and roughly 2x points per
  iteration. 2 gives visibly smoother outlines on large shapes; it also rounds sharp corners, so
  keep 0 or 1 for hard-edged designs.
- A good high-detail pair is `--epsilon 0.5 --smooth 2`.

### 9.3 More colour detail in the fills: `--colors`, `--min-area`, `--vectorizer`

- `--colors` (CLI 12, UI 8): raise to 16 to 24 for shading and gradients. More regions, more strokes.
- `--min-area` (30 px²): lower it to keep small details such as eye highlights; raise it at a large
  `--max-size` to avoid specks.
- `--vectorizer vtracer`: stacked polygons with smoother gradients; it ignores `--epsilon`/`--smooth`.
- `--no-denoise` keeps fine texture that the bilateral filter would flatten (but also keeps JPEG noise).

### 9.4 Better lines: `--line-method`, `--line-width`

- `xdog` keeps one centre line per ink line with its measured width; `canny` doubles lines and uses
  a fixed width, so it looks worse on drawings.
- Increase `--line-width` with `--max-size` (9.1). `--line-color sample` avoids heavy black lines on
  coloured art.

### 9.5 Render resolution: `--resolution`

`--resolution` (default 1024, UI up to 4096; scenes 1280) only changes the PNG/MP4 size. The
object itself is vector, so re-rendering the saved `.blend` at any size is sharp as long as the
strokes have enough points (9.1, 9.2). If the render looks blocky at 2048 or 4096, the cause is
the working size or `--epsilon`, not the render setting.

### 9.6 In Blender, after the build

The `.blend` holds ordinary Grease Pencil v3 data, so Blender's own tools add detail without
re-running the pipeline: a **Subdivide** modifier (more points per stroke) and a **Smooth**
modifier (rounder curves) on the object, or Edit Mode > Stroke > Subdivide / Smooth for selected
strokes. Point thickness can be raised with a **Thickness** modifier.

### 9.7 Recommended presets

| Goal | Options |
|------|---------|
| Default (balanced; UI preset "Default") | `--max-size 1024 --epsilon 1.0 --smooth 1 --colors 12` |
| High detail (UI preset "High detail") | upscaled input >= 2048 px, `--max-size 2048 --epsilon 0.5 --smooth 2 --line-width 4 --colors 20 --min-area 60 --resolution 2048` |
| Maximum fills fidelity | the above with `--vectorizer vtracer --colors 24` |
| Light and fast (many characters in a scene; UI preset "Light and fast", with `--min-area 20`) | `--max-size 768 --epsilon 1.5 --colors 8` |

For scene items built from images, put the same values in the item's `pipeline` dict in
`scene.json`, e.g. `"pipeline": {"max_size": 2048, "epsilon": 0.5, "smooth": 2, "line_width": 4, "n_colors": 20, "min_area": 60}`
(the keys are `pipeline.Options` field names, so `--colors` is `n_colors`).

---

## 10. The exported .blend (for animators)

The `.blend` from `main.py` is built so it can be dropped into another **Blender 5** project and
animated straight away. Grease Pencil v3 data from Blender 5.x does not open in Blender 4.2 or older.

### 10.1 One asset

Everything belongs to one collection named after the character (`--name`, default `Character`):

| Item | What it is |
|------|------------|
| `Character` | The Grease Pencil object. |
| `Character_rig` | The armature (with `--rig`). Parent of the GP object and the reference. |
| `Character_rig_widgets` | Hidden child collection with the custom bone shapes. |
| `Character_reference` | Hidden, unselectable image empty with the packed source image (`--no-reference` leaves it out). |

The collection is marked as an asset with a 256 px thumbnail, a description and the tags
`character`, `grease pencil`, `2D` (and `rigged`). Open the file as, or put it in, an Asset Library
and drag the character in from the Asset Browser, or use File > Link / Append > Collection. Its
instance offset is the feet. The camera stays outside the collection. `--no-asset` skips the asset mark.

### 10.2 Names

Bones, vertex groups and layer groups share the part names with Blender's `.L`/`.R` suffix
(`upper_arm.L`, `forearm.R`, `thigh.L`, `shin.R`, `torso`, `head`), so X-Axis Mirror, Paste Pose
Flipped and Symmetrize work without setup. `.L` is the character's own left, on the right of a front
view. Layers are `<part>_<kind>.<side>` (`upper_arm_lines.L`, `torso_fills`, `thigh_caps.R`), so the
side suffix stays last. Materials are `Character_fill_000`, `Character_line_000`: plain Grease Pencil
stroke and fill materials, no node setups.

### 10.3 Rig

| Bone | Bone collection | Role |
|------|-----------------|------|
| `root` | Controls | At the feet (the origin). Parent of everything; moves the whole character. Holds the IK/FK switches as custom properties `ik_arm.L/R`, `ik_leg.L/R` (1 = IK, 0 = FK). Legs default to IK, arms to FK. The properties are library-overridable, so they work on a linked character. |
| `torso`, `head`, `upper_arm.L/R`, `forearm.L/R`, `thigh.L/R`, `shin.L/R` | FK | Deform bones. Their heads sit on the detected joints, so the rest pose is the drawn pose (no T-pose: re-posing the drawing would distort it). |
| `hand_ik.L/R`, `foot_ik.L/R` | IK | IK targets at the wrists (parent `torso`) and ankles (parent `root`). |
| `elbow_pole.L/R`, `knee_pole.L/R` | IK | Pole targets in the picture plane; they set which way the joint bends. |

All bones lie in the XZ picture plane with their local Z axis pointing at the camera. Rotation mode is
XYZ Euler with X and Y locked, so a bone turns within the drawing around Z; movement along local Z
(towards the camera) is locked too, and so are the IK chains' X and Y, so IK keeps limbs flat. The
pole angles are fitted so switching IK on leaves the rest pose unchanged. The switches drive the IK
constraint influence through plain drivers (no Python expression), so they work without "Auto Run
Python Scripts".

Bone shapes: a ring for `root`, outlines for the FK bones, a circle for `head`, squares for IK
targets, diamonds for poles. Colours: blue = left, red = right, yellow = centre.

The strokes deform through an Armature modifier and vertex groups, never bone parenting, so
redrawing or adding strokes later only needs weights. `--skinning` picks smooth or rigid weights (3.6).

### 10.4 Animation

With `--animate` (or `--mp4`) the demo wave goes into its own action `Character_demo_wave` with a
fake user. The saved file opens in the rest pose with no action assigned; pick the action in the
Action Editor to see it, or pass `--keep-animation` to save it assigned. Keying FK rotations on an IK
chain does nothing while its switch is 1, so the built-in animations (the demo, `anim=` in scenes)
switch the chains they key to FK.

### 10.5 Clean data

- Origin at the feet (bottom centre of the drawing); every object has scale 1; metric units with
  1 unit = 1 m, so `--height` is the height in metres.
- Draw order: inside each part, joint caps, fills, then lines (bottom to top); parts go legs, torso,
  head, arms. `--far-side left|right` puts that side's arm and leg behind the torso.
- All external data is packed. The reference image is the source image resized and cropped like
  stage 1, so it lines up with the strokes; unhide `Character_reference` in the Outliner to trace over it.
