"""Original soundtrack for the Rainlight film: warm pads, soft bells and the sound of the water, all synthesised here.
python film/score.py out.wav"""
import sys
import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt, fftconvolve
from scipy.io import wavfile

SR, T = 48000, 51.25
n = int(SR * T); t = np.arange(n) / SR; rng = np.random.default_rng(7)
START = [0, 8.25, 15.5, 22.75, 31.0, 38.25]                # where each shot begins
hz = lambda m: 440 * 2 ** ((m - 69) / 12)
bp = lambda x, a, b, o=2: sosfilt(butter(o, [a, b], "band", fs=SR, output="sos"), x)
lp = lambda x, a, o=2: sosfilt(butter(o, a, "low", fs=SR, output="sos"), x)


def ramp(points):
    x, y = zip(*points)
    return np.interp(t, x, y)


# one chord per shot, moving over a D pedal: Dmaj9, Bm11, Gmaj9, A6sus, Em9, then Gmaj9 to Dmaj9 for the evening
CH = [(0, [38, 50, 57, 61, 66, 69]), (8.25, [35, 47, 57, 62, 66, 73]), (15.5, [31, 47, 54, 59, 62, 69]), (22.75, [33, 45, 57, 62, 66, 71]),
      (31.0, [40, 52, 55, 62, 66, 71]), (38.25, [31, 47, 54, 59, 66, 69]), (43.5, [38, 50, 57, 61, 66, 76])]
mix = np.zeros((n, 2))
for i, (a, notes) in enumerate(CH):
    b = CH[i + 1][0] if i + 1 < len(CH) else T
    env = np.clip((t - a + 1.1) / 2.6, 0, 1) * np.clip((b + 1.5 - t) / 2.6, 0, 1); env = env * env * (3 - 2 * env)
    for j, m in enumerate(notes):
        for side in (0, 1):
            v = np.zeros(n)
            for d in (-.06, .0, .055):                      # three slightly detuned voices
                f = hz(m + d + (side - .5) * .03); ph = rng.uniform(0, 6.28); vib = .0016 * np.sin(2 * np.pi * (.13 + .03 * j) * t + ph)
                p = 2 * np.pi * f * (t + vib / 5) + ph
                v += np.sin(p) + .32 * np.sin(2 * p + ph) + .14 * np.sin(3 * p) + .05 * np.sin(4 * p)
            pan = .5 + .42 * np.sin(j * 1.9 + i) * (1 if side else -1)
            mix[:, side] += v * env * pan * (.026 if m < 36 else .044 if m < 45 else .030) * (1 + .15 * np.sin(2 * np.pi * .09 * t + j))
pad = np.stack([lp(mix[:, s], 2600) for s in (0, 1)], 1) * ramp([(0, 0), (3, .8), (16, .9), (31, 1), (38, 1.1), (44, 1.35), (48, 1.1), (T, 0)])[:, None]

# bells: a slow line that opens up in the middle of the film
bells = np.zeros((n + SR * 6, 2))
line = [(2.2, 78, .6), (4.6, 81, .5), (7.0, 85, .55), (9.4, 83, .6), (10.6, 78, .5), (12.6, 81, .55), (14.4, 74, .5), (15.9, 83, .8), (17.1, 86, .7), (18.3, 90, .65), (20.1, 88, .6), (21.6, 83, .55),
        (23.3, 81, .7), (24.5, 85, .6), (25.7, 88, .6), (27.5, 86, .6), (29.3, 81, .5), (31.4, 83, .75), (32.6, 86, .7), (33.8, 90, .75), (35.0, 93, .7), (36.8, 88, .55), (38.6, 83, .8), (40.2, 86, .65), (41.8, 90, .6),
        (43.6, 93, .85), (43.75, 78, .6), (45.4, 90, .55), (47.0, 85, .45), (48.6, 81, .35)]
for k, (a, m, g) in enumerate(line):
    d = np.arange(int(SR * 5)) / SR; f = hz(m - 12)
    s = sum(w * np.sin(2 * np.pi * f * r * d) * np.exp(-d * q) for r, w, q in ((1, 1, 1.0), (2.0, .45, 1.7), (3.01, .16, 3.0), (5.4, .05, 6.0))) * (1 - np.exp(-d * 180))
    i = int(a * SR); pn = .5 + .3 * np.sin(k * 2.4)
    bells[i:i + len(s), 0] += s * g * (1 - pn); bells[i:i + len(s), 1] += s * g * pn
bells = bells[:n] * .115

# water: distant wash, a close roar at the falls, and single drops near the lagoon
def noise(a, b):
    x = np.stack([bp(rng.normal(size=n), a, b) for _ in (0, 1)], 1)
    return x / x.std()
slow = 1 + .18 * np.interp(t, np.arange(0, T + 1), rng.normal(size=int(T) + 2))
wash = noise(250, 2800) * (ramp([(0, .1), (7.8, .14), (9, .5), (15, .62), (17, .8), (23, .75), (24.5, .32), (31, .3), (33, .5), (38, .42), (44, .24), (T, 0)]) * slow)[:, None]
roar = noise(60, 420) * ramp([(0, 0), (9, .12), (15, .3), (17, .75), (22, .7), (24.5, .12), (34, .2), (40, .1), (T, 0)])[:, None]
drops = np.zeros((n, 2))
for _ in range(150):
    a = rng.uniform(8.5, 47); d = np.arange(int(SR * .09)) / SR; f = rng.uniform(900, 2600); s = np.sin(2 * np.pi * f * d * (1 + d * rng.uniform(1.5, 5))) * np.exp(-d * 55) * rng.uniform(.1, 1) ** 2
    i = int(a * SR); pn = rng.uniform(.1, .9); drops[i:i + len(s), 0] += s * (1 - pn); drops[i:i + len(s), 1] += s * pn
wet = pad * .55 + bells * 1.1 + drops * .035
m = int(SR * 3.8); q = np.arange(m) / SR; out = []
for s in (0, 1):                                          # a large, soft hall
    ir = lp(rng.normal(size=m), 5200) * np.exp(-q * 1.75) * np.clip(q / .02, 0, 1); ir /= np.sqrt((ir ** 2).sum())
    out.append(fftconvolve(wet[:, s], ir)[:n])
x = pad + bells * .8 + np.stack(out, 1) * .55 + wash * .040 + roar * .026 + drops * .012
x = np.stack([sosfiltfilt(butter(2, 32, "high", fs=SR, output="sos"), x[:, s]) for s in (0, 1)], 1)
x = .84 * x + .36 * x[:, ::-1]                            # keep a firm centre
x *= (np.clip(t / 1.2, 0, 1) * np.clip((T - t) / 2.6, 0, 1) ** 1.5)[:, None]
x = np.tanh(x / np.abs(x).max() * 1.25) / np.tanh(1.25) * .84
wavfile.write(sys.argv[1], SR, (x * 32767).astype(np.int16))
print("score", round(T, 2), "s  rms by shot", [round(float(20 * np.log10(np.sqrt((x[int(a * SR):int(b * SR)] ** 2).mean()))), 1) for a, b in zip(START, START[1:] + [T])], "dB  peak", round(float(np.abs(x).max()), 2))
