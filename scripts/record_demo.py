"""Record a baseline run as a GIF: thickness map on the left, gun camera on the right.

    python scripts/record_demo.py --scene cross --out docs/assets/planner_cross.gif
"""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from self_evolving_harness import SCENES, SprayEnv, TaskConfig
from self_evolving_harness.baselines import BASELINES
from self_evolving_harness.render import gun_view, overview

W, H, BAR = 480, 360, 34

ap = argparse.ArgumentParser()
ap.add_argument("--agent", default="planner", choices=list(BASELINES))
ap.add_argument("--scene", default="cross", choices=list(SCENES))
ap.add_argument("--every", type=int, default=8, help="motion pieces per video frame")
ap.add_argument("--out", type=Path, default=Path("docs/assets/planner_cross.gif"))
a = ap.parse_args()

frames, ticks = [], 0
font = ImageFont.load_default(size=15)


def snapshot(env):
    s = env.score()
    canvas = Image.new("RGB", (2 * W, H + BAR), "white")
    canvas.paste(overview(env.sim, env.path, camera=(3.8, -4.3, 3.9), width=W, height=H), (0, 0))
    canvas.paste(gun_view(env.sim, W, H), (W, 0))
    d = ImageDraw.Draw(canvas)
    d.text((10, H + 8), "film: red = bare, green = on target, blue = too thick", "#333", font)
    d.text((W + 10, H + 8), f"gun camera    painted {s['painted']:.0%}    score {s['total']:.2f}",
           "#333", font)
    frames.append(canvas.quantize(96, dither=Image.Dither.NONE))


def on_frame(env):
    global ticks
    if ticks % a.every == 0:
        snapshot(env)
    ticks += 1


env = SprayEnv(a.scene, TaskConfig(images=False), on_frame=on_frame)
print(BASELINES[a.agent](env))
snapshot(env)
a.out.parent.mkdir(parents=True, exist_ok=True)
frames[0].save(a.out, save_all=True, append_images=frames[1:], loop=0,
               duration=[70] * (len(frames) - 1) + [2500], optimize=True)
print(f"{len(frames)} frames, {a.out.stat().st_size / 1e6:.1f} MB")
