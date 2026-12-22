"""Join the rendered shots with dissolves, fade in and out, add the soundtrack.
python film/encode.py FRAMES_DIR score.wav out.mp4 [--width 3840] [--crf 17]"""
import argparse
import glob
import json
import os
import subprocess

ap = argparse.ArgumentParser()
ap.add_argument("frames"); ap.add_argument("score"); ap.add_argument("out")
ap.add_argument("--width", type=int, default=3840); ap.add_argument("--crf", type=float, default=17); ap.add_argument("--preset", default="slow")
a = ap.parse_args()
here = os.path.dirname(os.path.abspath(__file__))
film = json.loads(subprocess.check_output(["node", "-e", f"const f=require('{here}/shots.js');console.log(JSON.stringify({{fps:f.fps,fade:f.fade,shots:f.shots.map(s=>[s.id,s.dur])}}))"]))
cmd, chain, at, prev = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"], [], 0.0, "0:v"
for i, (sid, dur) in enumerate(film["shots"]):
    n = len(glob.glob(f"{a.frames}/{sid}/*.jpg"))
    assert n == round(dur * film["fps"]), f"{sid}: {n} of {round(dur * film['fps'])} frames"
    cmd += ["-framerate", str(film["fps"]), "-i", f"{a.frames}/{sid}/%04d.jpg"]
    chain.append(f"[{i}:v]scale={a.width}:-2:flags=lanczos:in_range=pc:out_range=tv:in_color_matrix=bt601:out_color_matrix=bt709,format=yuv420p,setsar=1,settb=1/{film['fps']}[v{i}]")
last, total = "v0", film["shots"][0][1]
for i, (sid, dur) in enumerate(film["shots"][1:], 1):
    chain.append(f"[{last}][v{i}]xfade=transition=fade:duration={film['fade']}:offset={total - film['fade']}[x{i}]"); last = f"x{i}"; total += dur - film["fade"]
assert total < 60
chain.append(f"[{last}]fade=t=in:st=0:d=1.2,fade=t=out:st={total - 1.6}:d=1.6[v]")
chain.append(f"[{len(film['shots'])}:a]loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000[a]")
cmd += ["-i", a.score, "-filter_complex", ";".join(chain), "-map", "[v]", "-map", "[a]", "-t", str(total), "-c:v", "libx264", "-preset", a.preset, "-crf", str(a.crf), "-profile:v", "high", "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", a.out]
subprocess.check_call(cmd)
print(a.out, round(total, 2), "s", round(os.path.getsize(a.out) / 1e6, 1), "MB")
