# Rainlight

An original indoor botanical garden, designed and modelled entirely in code: a 34 m tall glass-roofed forest whose roof swirls down into a single timber trunk and pours its rain into a lagoon.

It was inspired by the idea of Muguang Forest in Chongqing (a full-height indoor forest with a waterfall), but every form here is new.

![Arrival, daylight](renders/01_rainlight_d.jpg)

**Watch the film:** [`film/rainlight_4k.mp4`](film/rainlight_4k.mp4) (51 seconds, 3840 x 2160, 24 fps, with sound). If your device can't play it, use the [1080p copy](film/rainlight_1080p.mp4).

## What is in the design

| Part | Idea |
| --- | --- |
| **The Calyx** | The roof is a timber and glass gridshell that funnels into one lattice trunk at the centre. Its ribs split like leaf veins as they climb, and the rain collected by the roof falls down the middle. There are no other columns in the hall. |
| **Strata Falls** | A 26 m, two-stage waterfall with seven side streams over a cliff of stacked stone ledges. |
| **Terraces** | Five flowing planted balconies with living walls, trailing vines and glazed galleries behind them. |
| **Spiral skywalk** | A timber deck that climbs one and a fifth turns around the hall, hung from the roof on steel rods. |
| **Seed pods** | Three woven timber rooms suspended in the canopy. |
| **Floating gardens** | Eight planted dishes hung at different heights. |
| **Rain chandelier** | About a thousand glass droplets around the trunk. |
| **Lagoon** | Stone discs hovering above the water between giant lily pads and lotus. |
| **Outside** | A glass front and a bladed rear skin, a reflecting pool, a causeway, a park and a skyline. |

Planting: 21 procedural species in several variants each, about 17,000 individually placed plants.

## What is in this folder

- `film/`: the finished film, its shot list, its soundtrack generator and the scripts that render and edit it
- `renders/`: 3840 x 2160 path-traced images, daylight and blue hour
- `rainlight.blend`: the finished Blender scene (Blender 5.x, Cycles), with eight composed cameras. The collection `Lighting - blue hour` holds the evening rig
- `rainlight.glb`: a portable copy for any 3D program (6 million triangles, simplified materials, plants stored as shared copies)
- `explorer/`: the interactive real-time version for the browser
- `rainlight/`: the generators for geometry, plants, materials, lighting and cameras
- `build.py`, `render.py`, `sunmap.py`, `post.py`, `export_web.py`, `export_glb.py`, `gallery.py`: the pipeline

## Run the explorer

```bash
python -m http.server 8000 --directory explorer
```

Open http://localhost:8000. Drag to look, `W A S D` or scroll to move, `Q` / `E` for down and up, `Shift` for faster. The slider runs from daylight to blue hour.

## Rebuild everything

```bash
pip install bpy numpy scipy numba opencv-python-headless OpenEXR

python build.py rainlight.blend                                  # geometry, planting, materials, lights (about 15 s)
python sunmap.py rainlight.blend sun_shadow 4096                 # sun depth map for the light shafts
python render.py rainlight.blend 01_rainlight a.exr --res 3840 2160 --spp 26   # add --night for blue hour
python post.py a.exr a.png --view 01_rainlight --shadow sun_shadow.npz         # haze, bloom, tone curve

export BLEND=$PWD/rainlight.blend
for s in orient day night env_day env_night sky_day sky_night; do python export_web.py bake.npz $s; done
python export_web.py bake.npz pack explorer/data                 # model for the explorer
python export_glb.py rainlight.glb                                # portable copy
python gallery.py FOLDER_WITH_PNGS                               # renders/ and the gallery in the explorer
```

The film uses the explorer's real-time renderer, one 4K frame at a time, averaging two to four moments per frame (needs Node, Playwright and ffmpeg; about three hours on four CPU cores without a GPU):

```bash
for k in 0 1 2 3; do node film/render.js frames 3840 2160 --part $k/4 & done; wait   # finished frames are skipped, so it can be resumed
python film/score.py score.wav
python film/encode.py frames score.wav film/rainlight_4k.mp4 --hevc --mbps 15              # HEVC
python film/encode.py frames score.wav film/rainlight_1080p.mp4 --width 1920 --mbps 13.5     # H.264
```

Cameras: `01_rainlight`, `02_canopy_terrace`, `03_calyx_vortex`, `04_falls`, `05_skywalk`, `06_lotus_water`, `07_crown_level`, `08_exterior`.

## How the light works

- **Renders**: Cycles path tracing with a sun, a physically based sky and hidden accent lights. The haze and light shafts are ray-marched afterwards against a shadow map of the sun, so they stay free of noise.
- **Explorer**: indirect light is baked in Cycles for every vertex and every plant, once for day and once for blue hour. The sun, its soft shadows, the reflections, the water and the light shafts are computed live.

The explorer uses [three.js](https://threejs.org) (MIT license, in `explorer/vendor`).
