"""Puts finished 4K frames into renders/ (archive quality) and explorer/img (web quality), and writes the gallery markup.

python gallery.py FOLDER_WITH_PNGS        files are named <camera>_d.png (day) or <camera>_n.png (blue hour)
"""
import os
import re
import sys

import cv2

ROOT = os.path.dirname(os.path.abspath(__file__))
SHOTS = [
    ("01_rainlight_d", "Arrival, daylight", "The glass roof swirls down into one timber trunk, with rain falling inside it."),
    ("01_rainlight_n", "Arrival, blue hour", "Terrace edges, pods and the lagoon carry the light after sunset."),
    ("04_falls_d", "Strata Falls", "Twenty-six metres of water over stacked stone ledges."),
    ("05_skywalk_d", "Spiral skywalk", "A timber deck turns through the canopy, level with the falls."),
    ("03_calyx_vortex_d", "Under the Calyx", "Looking up from the lagoon through the ring of the skywalk."),
    ("02_canopy_terrace_d", "Canopy terrace", "A woven seed pod hangs over the lagoon."),
    ("07_crown_level_d", "Crown level", "Suspended gardens seen from the top terrace."),
    ("06_lotus_water_d", "Water level", "Stone discs float a hand above the water."),
    ("05_skywalk_n", "Skywalk, blue hour", "Light lines trace the handrails and the terraces."),
    ("08_exterior_n", "Outside, blue hour", "The forest glows through the glass, doubled in the pool."),
]

if __name__ == "__main__":
    src = sys.argv[1]
    for d in ("renders", "explorer/img"):
        os.makedirs(f"{ROOT}/{d}", exist_ok=True)
    html, total = [], 0
    for name, title, text in SHOTS:
        p = f"{src}/{name}.png"
        if not os.path.exists(p):
            print("missing", name)
            continue
        im = cv2.imread(p)
        h, w = im.shape[:2]
        cv2.imwrite(f"{ROOT}/renders/{name}.jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 96, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
        cv2.imwrite(f"{ROOT}/explorer/img/{name}.jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 86, cv2.IMWRITE_JPEG_PROGRESSIVE, 1])
        total += os.path.getsize(f"{ROOT}/explorer/img/{name}.jpg")
        if not html:
            cv2.imwrite(f"{ROOT}/explorer/img/poster.jpg", cv2.resize(im, (1920, 1080), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 82, cv2.IMWRITE_JPEG_PROGRESSIVE, 1])
        html.append(f'<figure><a href="img/{name}.jpg" target="_blank" rel="noopener" aria-label="Open {title} at full size"><img src="img/{name}.jpg" width="{w}" height="{h}" loading="lazy" alt="{title}. {text}"></a>'
                    f'<figcaption><b>{title}</b><span>{text}</span></figcaption></figure>')
    p = f"{ROOT}/explorer/index.html"
    t = open(p).read()
    t = re.sub(r'(<div id="track">).*?(</div>\n</dialog>)', lambda m: m[1] + "<!--RENDERS-->\n" + "\n".join(html) + "\n" + m[2], t, flags=re.S)
    open(p, "w").write(t)
    print(len(html), "frames,", round(total / 1e6, 1), "MB for the web")
