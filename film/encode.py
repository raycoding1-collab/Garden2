"""Join the rendered shots with dissolves, fade in and out, add the soundtrack.
python film/encode.py FRAMES_DIR score.wav out.mp4 [--width 3840] [--crf 17 | --mbps 14 [--hevc]]     (--mbps: two passes, for a fixed file size)"""
import argparse
import glob
import json
import os
import subprocess

ap = argparse.ArgumentParser()
ap.add_argument("frames"); ap.add_argument("score"); ap.add_argument("out")
ap.add_argument("--width", type=int, default=3840); ap.add_argument("--crf", type=float, default=17); ap.add_argument("--preset", default="slow"); ap.add_argument("--mbps", type=float); ap.add_argument("--hevc", action="store_true")
a = ap.parse_args()
here = os.path.dirname(os.path.abspath(__file__))
film = json.loads(subprocess.check_output(["node", "-e", f"const f=require('{here}/shots.js');console.log(JSON.stringify({{fps:f.fps,fade:f.fade,shots:f.shots.map(s=>[s.id,s.dur])}}))"]))
cmd, chain, at, prev = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"], [], 0.0, "0:v"
for i, (sid, dur) in enumerate(film["shots"]):
    n = len(glob.glob(f"{a.frames}/{sid}/*.jpg"))
    assert n == round(dur * film["fps"]), f"{sid}: {n} of {round(dur * film['fps'])} frames"
    cmd += ["-framerate", str(film["fps"]), "-i", f"{a.frames}/{sid}/%04d.jpg"]
    chain.append(f"[{i}:v]scale={a.width}:-2:flags=lanczos:in_range=pc:out_range=tv:in_color_matrix=bt601:out_color_matrix=bt709{',gblur=sigma=.6' if a.hevc else ''},format=yuv420p,setsar=1,settb=1/{film['fps']}[v{i}]")
last, total = "v0", film["shots"][0][1]
for i, (sid, dur) in enumerate(film["shots"][1:], 1):
    chain.append(f"[{last}][v{i}]xfade=transition=fade:duration={film['fade']}:offset={total - film['fade']}[x{i}]"); last = f"x{i}"; total += dur - film["fade"]
assert total < 60
chain.append(f"[{last}]fade=t=in:st=0:d=1.2,fade=t=out:st={total - 1.6}:d=1.6[v]")
chain.append(f"[{len(film['shots'])}:a]loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000[a]")
cmd += ["-i", a.score, "-filter_complex", ";".join(chain), "-map", "[v]", "-map", "[a]", "-t", str(total), "-c:v", "libx265" if a.hevc else "libx264", "-preset", a.preset, "-tag:v", "hvc1" if a.hevc else "avc1", "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", "-c:a", "aac", "-b:a", "256k"]
if a.width <= 1920 and not a.hevc:
    cmd += ["-level", "4.1", "-refs", "4"]                    # what older TVs and phones decode in hardware
end = ["-movflags", "+faststart", a.out]
if a.mbps:
    rate = ["-b:v", f"{a.mbps}M", "-maxrate", f"{a.mbps * 1.8}M", "-bufsize", f"{a.mbps * 3}M"]
    turn = lambda n: ["-x265-params", f"log-level=error:sao=0:pass={n}:stats={a.out}.log"] if a.hevc else ["-pass", str(n), "-passlogfile", a.out + ".log"]
    subprocess.check_call(cmd + rate + turn(1) + ["-f", "null", "/dev/null"])
    subprocess.check_call(cmd + rate + turn(2) + end)
    for f in glob.glob(glob.escape(a.out) + ".log*"):
        os.remove(f)
else:
    subprocess.check_call(cmd + ["-crf", str(a.crf)] + end)
print(a.out, round(total, 2), "s", round(os.path.getsize(a.out) / 1e6, 1), "MB")
