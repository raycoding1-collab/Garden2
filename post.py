"""Rainlight - photographic finishing of the linear renders.

python post.py in.exr out.png --shadow sun_shadow.npz [--night]
 1. physically based single-scattering haze: every pixel is ray-marched against a sun shadow map, giving noise-free light shafts
 2. bloom, exposure, AgX tone curve, gentle grade
"""
import argparse
import math
import os
import sys
os.environ.setdefault("NUMBA_NUM_THREADS", str(os.cpu_count()))
import cv2
import numba as nb
import numpy as np
import OpenEXR


def load(path):
    f = OpenEXR.File(path, separate_channels=True)
    out = {}
    for p in f.parts:
        for n, ch in p.channels.items():
            k = n.split(".")
            key = (k[-2], k[-1]) if len(k) > 1 else ("Combined", n)
            out[key] = ch.pixels
    g = lambda p, cs: np.stack([out[(p, c)] for c in cs], -1).astype(np.float32)
    names = {k[0] for k in out}
    cam = f.header()
    return g("Combined", "RGB"), g("Position", "XYZ"), names


@nb.njit(fastmath=True, cache=True)
def _hash(x, y, z):
    n = (x * 374761393 + y * 668265263 + z * 1274126177) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFF) / 65535.0


@nb.njit(fastmath=True, cache=True)
def _vnoise(x, y, z):
    ix, iy, iz = int(math.floor(x)), int(math.floor(y)), int(math.floor(z))
    fx, fy, fz = x - ix, y - iy, z - iz
    fx, fy, fz = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy), fz * fz * (3 - 2 * fz)
    r = 0.0
    for i in range(2):
        for j in range(2):
            for k in range(2):
                w = (fx if i else 1 - fx) * (fy if j else 1 - fy) * (fz if k else 1 - fz)
                r += w * _hash(ix + i, iy + j, iz + k)
    return r


@nb.njit(parallel=True, fastmath=True, cache=True)
def march(pos, cam, sun, sm, origin, ax, ay, scale, blobs, dens, hfall, g, steps, seed, sun_c, amb_c, zmax):
    H, W = pos.shape[:2]
    out = np.zeros((H, W, 4), np.float32)
    n = sm.shape[0]
    pg = (1 - g * g) / (4 * math.pi)
    for y in nb.prange(H):
        for x in range(W):
            dx, dy, dz = pos[y, x, 0] - cam[0], pos[y, x, 1] - cam[1], pos[y, x, 2] - cam[2]
            L = math.sqrt(dx * dx + dy * dy + dz * dz)
            if L < 1e-3 or not math.isfinite(L) or L > 1e4 or (pos[y, x, 0] == 0 and pos[y, x, 1] == 0 and pos[y, x, 2] == 0):
                out[y, x, 3] = 1.0
                continue
            dx, dy, dz = dx / L, dy / L, dz / L
            LL = min(L, 95.0)
            if dz > 1e-4:
                LL = min(LL, max(0.0, (zmax - cam[2]) / dz))
            mu = dx * sun[0] + dy * sun[1] + dz * sun[2]
            ph = pg / (1 + g * g - 2 * g * mu) ** 1.5 + 0.02
            st = LL / steps
            j = _hash(x, y, seed)
            T, sr, ar = 1.0, 0.0, 0.0
            for i in range(steps):
                t = (i + j) * st
                px, py, pz = cam[0] + dx * t, cam[1] + dy * t, cam[2] + dz * t
                d = dens * (0.45 + math.exp(-max(pz, 0.0) * hfall))
                d *= 0.55 + 0.9 * (0.65 * _vnoise(px * 0.16 + 7, py * 0.16, pz * 0.13) + 0.35 * _vnoise(px * 0.5, py * 0.5, pz * 0.42))
                for b in range(blobs.shape[0]):
                    ex, ey, ez = (px - blobs[b, 0]) / blobs[b, 3], (py - blobs[b, 1]) / blobs[b, 3], (pz - blobs[b, 2]) / blobs[b, 4]
                    q = ex * ex + ey * ey + ez * ez
                    if q < 9:
                        d += blobs[b, 5] * math.exp(-q) * (0.35 + 1.3 * _vnoise(px * 0.9 + 3, py * 0.9, pz * 0.55))
                rx, ry, rz = px - origin[0], py - origin[1], pz - origin[2]
                u = (rx * ax[0] + ry * ax[1] + rz * ax[2]) * scale + n * 0.5
                v = (rx * ay[0] + ry * ay[1] + rz * ay[2]) * scale + n * 0.5
                h = rx * sun[0] + ry * sun[1] + rz * sun[2]
                vis = 0.0
                iu, iv = int(u), int(v)
                if 1 <= iu < n - 1 and 1 <= iv < n - 1:
                    fu, fv = u - iu, v - iv
                    a = 1.0 if sm[iv, iu] < h + 0.15 else 0.0
                    b2 = 1.0 if sm[iv, iu + 1] < h + 0.15 else 0.0
                    c = 1.0 if sm[iv + 1, iu] < h + 0.15 else 0.0
                    e = 1.0 if sm[iv + 1, iu + 1] < h + 0.15 else 0.0
                    vis = (a * (1 - fu) + b2 * fu) * (1 - fv) + (c * (1 - fu) + e * fu) * fv
                k = d * st
                sr += T * k * vis * ph
                ar += T * k
                T *= math.exp(-k)
            out[y, x, 0] = sr * sun_c[0] + ar * amb_c[0]
            out[y, x, 1] = sr * sun_c[1] + ar * amb_c[1]
            out[y, x, 2] = sr * sun_c[2] + ar * amb_c[2]
            out[y, x, 3] = T
    return out


# ---------------------------------------------------------------- AgX (Troy Sobotka's transform, B. Wrensch fit)
_IN = np.array([[0.842479062253094, 0.0784335999999992, 0.0792237451477643], [0.0423282422610123, 0.878468636469772, 0.0791661274605434], [0.0423756549057051, 0.0784336, 0.879142973793104]], np.float32)
_OUT = np.linalg.inv(_IN).astype(np.float32)


def agx(x, sat=1.0, contrast=1.0, power=1.0):
    x = np.maximum(x, 1e-10) @ _IN.T
    x = np.clip((np.log2(np.maximum(x, 1e-10)) + 12.47393) / (4.026069 + 12.47393), 0, 1)
    if contrast != 1.0:
        x = np.clip(0.606 + (x - 0.606) * contrast, 0, 1)
    x2, x4 = x * x, (x * x) ** 2
    y = 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232
    y = np.maximum(y, 0) ** power
    lum = (y @ np.array([0.2126, 0.7152, 0.0722], np.float32))[..., None]
    y = lum + (y - lum) * sat
    y = y @ _OUT.T
    return np.clip(y, 0, 1)            # already display encoded (~2.2)


def bloom(img, thr, amt):
    h, w = img.shape[:2]
    lum = img.max(-1, keepdims=True)
    b = img * np.clip((lum - thr) / np.maximum(lum, 1e-6), 0, 1)
    b = np.minimum(b, 40.0)
    acc = np.zeros_like(img)
    cur = b
    tot = 0
    for i in range(7):
        cur = cv2.resize(cur, (max(cur.shape[1] // 2, 2), max(cur.shape[0] // 2, 2)), interpolation=cv2.INTER_AREA)
        g = cv2.GaussianBlur(cur, (0, 0), 1.6)
        wt = [0.8, 1, 1, 0.9, 0.7, 0.5, 0.3][i]
        acc += cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC) * wt
        tot += wt
    return img + np.maximum(acc, 0) / tot * amt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp"); ap.add_argument("out")
    ap.add_argument("--shadow", default="sun_shadow.npz")
    ap.add_argument("--cam", nargs=3, type=float)
    ap.add_argument("--view", help="camera name from rainlight/cameras.py")
    ap.add_argument("--ev", type=float, default=0.0)
    ap.add_argument("--fog", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=96)
    ap.add_argument("--shaft", type=float, default=1.0)
    ap.add_argument("--amb", type=float, default=1.0)
    ap.add_argument("--g", type=float, default=0.35)
    ap.add_argument("--night", action="store_true")
    a = ap.parse_args()
    img, pos, _ = load(a.inp)
    img = np.nan_to_num(np.maximum(img, 0), posinf=100)
    from rainlight.cameras import CAMS
    cam = np.array(a.cam or CAMS[a.view]["loc"], np.float64)
    S = np.load(a.shadow)
    from rainlight.site_plan import pol, FALL_PHI, D
    blobs = []
    for r, dp, z, s, h, k in ((21.0, 0, 0.8, 4.2, 3.2, 0.022), (24.8, 0, 9.4, 2.6, 2.4, 0.018), (22.6, 8, 1.0, 3.0, 2.0, 0.012), (21.0, -10, 1.0, 3.0, 2.0, 0.012), (0.0, 0, 0.6, 3.4, 2.0, 0.010)):
        p = pol(r, FALL_PHI + D(dp), z)
        blobs.append([p[0], p[1], p[2], s, h, k * a.fog])
    if a.night:
        sunc, amb = np.array([0.0, 0.0, 0.0]), np.array([0.050, 0.075, 0.115])
    else:
        sunc, amb = np.array([20.0, 16.6, 12.4]) * a.shaft, np.array([0.050, 0.070, 0.074]) * a.amb
    fog = march(pos.astype(np.float64), cam, S["sun"].astype(np.float64), S["sm"].astype(np.float32), S["origin"].astype(np.float64), S["ax"].astype(np.float64), S["ay"].astype(np.float64),
                float(S["scale"]), np.array(blobs, np.float64), 0.0034 * a.fog, 0.07, a.g, a.steps, 3, sunc, amb, 41.0)
    # the jittered march is smoothed along surfaces with a joint filter
    z = np.linalg.norm(pos - cam.astype(np.float32), axis=-1)
    k = max(int(img.shape[1] / 960), 1) * 2 + 1
    fs = cv2.GaussianBlur(fog, (0, 0), 0.9 * img.shape[1] / 960)
    img = img * fog[..., 3:] + fs[..., :3]
    img *= 2.0 ** a.ev
    img = bloom(img, 1.6 if not a.night else 1.2, 0.35 if not a.night else 0.55)
    y = agx(img, sat=1.22, contrast=1.16, power=1.04)
    h, w = y.shape[:2]
    yy, xx = np.mgrid[-1:1:h * 1j, -1:1:w * 1j]
    y = y * (1 - 0.13 * np.clip((xx ** 2 * 0.8 + yy ** 2 * 0.6), 0, 2)[..., None] ** 1.5).astype(np.float32)
    # split tone: cool shadows, warm lights
    l = (y @ np.array([0.2126, 0.7152, 0.0722], np.float32))[..., None]
    y = y + (1 - l) ** 3 * np.array([-0.006, 0.002, 0.008], np.float32) + l ** 2 * np.array([0.012, 0.004, -0.014], np.float32)
    # local micro-contrast
    s = 1.1 * w / 1920
    y = y + 0.22 * (y - cv2.GaussianBlur(y, (0, 0), s))
    rng = np.random.default_rng(1)
    y = y + rng.normal(0, 0.0028, y.shape[:2])[..., None]
    out = (np.clip(y, 0, 1)[..., ::-1] * 255 + 0.5).astype(np.uint8)
    cv2.imwrite(a.out, out, [cv2.IMWRITE_PNG_COMPRESSION, 6] if a.out.endswith("png") else [cv2.IMWRITE_JPEG_QUALITY, 95])
    print("post", a.out, out.shape, "mean", out.mean().round(1))


if __name__ == "__main__":
    main()
