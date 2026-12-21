"""Rainlight - composed viewpoints. (location, target, lens mm, f-stop or None, focus point or None)"""
from .site_plan import *


def _e(l, deg, back, up):
    return tuple(pol(float(edge(l, D(deg))) + back, D(deg), LEVELS[l] + up))


CAMS = {
    "01_rainlight": dict(loc=(-7.0, -26.6, 4.6), tgt=(-5.2, 0.0, 10.6), lens=17),
    "02_canopy_terrace": dict(loc=_e(2, 31, -0.1, 2.0), tgt=(-15.0, 3.6, 8.8), lens=19),
    "03_calyx_vortex": dict(loc=(-9.2, -9.6, 1.75), tgt=(-2.2, -1.0, 17.0), lens=14),
    "04_falls": dict(loc=(-26.6, -1.6, 2.5), tgt=(-14.6, 12.0, 8.9), lens=17),
    "05_skywalk": dict(loc=(-1.9, -12.0, 10.6), tgt=(-15.0, 5.0, 8.8), lens=18),
    "06_lotus_water": dict(loc=(-2.6, -12.6, 0.42), tgt=(-13.0, 1.2, 2.6), lens=30, fstop=2.0, focus=(-6.0, -8.0, 0.3)),
    "07_crown_level": dict(loc=_e(4, 62, -0.1, 2.2), tgt=(-9.0, -6.0, 13.5), lens=17),
    "08_exterior": dict(loc=(-23.0, -61.0, 1.6), tgt=(-3.0, 0.0, 14.8), lens=18),
}
NIGHT = {"01_rainlight", "05_skywalk", "03_calyx_vortex", "08_exterior"}
