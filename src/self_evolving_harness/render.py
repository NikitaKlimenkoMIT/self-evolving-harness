"""Ray-cast rendering: the agent's gun camera and a third-person heat map."""
from __future__ import annotations

import math

import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw

SKY = np.array([0.62, 0.68, 0.76])
PAINT = np.array([0.95, 0.75, 0.10])
STEEL = np.array([0.52, 0.53, 0.55])
FLOOR = np.array([0.45, 0.45, 0.47])
HIDING_UM = 35.0  # film thickness at which paint starts to hide the steel


def paint_colors(thickness_um, is_floor):
    """What a camera sees. Paint saturates quickly, so thick and thin look alike."""
    bare = np.where(is_floor[:, None], FLOOR, STEEL)
    alpha = (1 - np.exp(-thickness_um / HIDING_UM))[:, None]
    return bare * (1 - alpha) + PAINT * alpha


def heat_colors(thickness_um, is_floor, target_um=150.0):
    """What the scorer sees: red = bare, green = on target, blue = double or more."""
    hue = np.clip(thickness_um / target_um, 0, 2) * 2  # 0 red, 2 green, 4 blue
    offsets = np.array([0.0, 4.0, 2.0])
    k = (hue[:, None] + offsets) % 6
    rgb = np.clip(np.abs(k - 3) - 1, 0, 1)
    return np.where(is_floor[:, None], FLOOR, rgb)


def cast_image(sim, pos, forward, colors, width, height, fov_deg):
    """Shade per-vertex colours from a camera at `pos`. Returns (uint8 image, depth)."""
    forward = np.asarray(forward, float) / np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    tan_x = math.tan(math.radians(fov_deg) / 2)
    xs = ((np.arange(width) + 0.5) / width * 2 - 1) * tan_x
    ys = (1 - (np.arange(height) + 0.5) / height * 2) * tan_x * height / width
    gx, gy = np.meshgrid(xs, ys)
    dirs = forward + gx[..., None] * right + gy[..., None] * up
    dirs = (dirs / np.linalg.norm(dirs, axis=-1, keepdims=True)).reshape(-1, 3)
    rays = np.concatenate([np.broadcast_to(pos, dirs.shape), dirs], 1).astype(np.float32)
    r = sim.scene.cast_rays(o3d.core.Tensor(rays))
    depth = r["t_hit"].numpy()
    hit = np.isfinite(depth)
    img = np.tile(SKY, (len(depth), 1))
    if hit.any():
        uv = r["primitive_uvs"].numpy()[hit].astype(float)
        weights = np.stack([1 - uv.sum(1), uv[:, 0], uv[:, 1]], 1)
        verts = sim.tris[r["primitive_ids"].numpy()[hit].astype(np.int64)]
        base = (colors[verts] * weights[..., None]).sum(1)
        facing = np.abs((r["primitive_normals"].numpy()[hit] * dirs[hit]).sum(1))
        fog = np.exp(-depth[hit] / 25.0)[:, None]
        img[hit] = base * (0.25 + 0.75 * facing[:, None]) * fog + SKY * (1 - fog)
    img = (np.clip(img, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
    return img.reshape(height, width, 3), depth.reshape(height, width)


def gun_view(sim, width=320, height=240, fov_deg=75.0) -> Image.Image:
    """The agent's only view: a camera on the gun, crosshair on the spray axis."""
    img, _ = cast_image(sim, sim.pos, sim.forward(), paint_colors(sim.thick, sim.is_floor),
                        width, height, fov_deg)
    img = Image.fromarray(img)
    d = ImageDraw.Draw(img)
    cx, cy = width // 2, height // 2
    for a, b in ((-12, -4), (4, 12)):
        d.line([(cx + a, cy), (cx + b, cy)], fill=(255, 60, 50))
        d.line([(cx, cy + a), (cx, cy + b)], fill=(255, 60, 50))
    return img


def overview(sim, path=(), camera=(3.2, -3.6, 3.4), look_at=(0.3, 0, 1.5), width=640, height=480,
             fov_deg=50.0) -> Image.Image:
    """Third-person thickness map. `path` holds (start, end, spraying) segments."""
    camera, look_at = np.asarray(camera, float), np.asarray(look_at, float)
    img, depth = cast_image(sim, camera, look_at - camera, heat_colors(sim.thick, sim.is_floor),
                            width, height, fov_deg)
    f = (look_at - camera) / np.linalg.norm(look_at - camera)
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    focal = width / 2 / math.tan(math.radians(fov_deg) / 2)

    def project(p):
        rel = np.asarray(p, float) - camera
        z = rel @ f
        x, y = width / 2 + focal * (rel @ r) / z, height / 2 - focal * (rel @ u) / z
        return x, y, np.linalg.norm(rel)

    pic = Image.fromarray(img)
    d = ImageDraw.Draw(pic)

    def segment(a, b, color, w):
        n = max(1, int(np.linalg.norm(np.subtract(b, a)) / 0.05))
        pts = [project(a + (np.asarray(b) - a) * i / n) for i in range(n + 1)]
        for (x0, y0, z0), (x1, y1, _) in zip(pts, pts[1:], strict=False):
            xi, yi = int(x0), int(y0)
            if 0 <= xi < width and 0 <= yi < height and z0 < depth[yi, xi] + 0.02:
                d.line([(x0, y0), (x1, y1)], fill=color, width=w)

    for a, b, spraying in path:
        segment(np.asarray(a), np.asarray(b), (235, 170, 20) if spraying else (60, 62, 68),
                3 if spraying else 1)
    segment(sim.pos - 0.25 * sim.forward(), sim.pos, (20, 20, 24), 7)
    return pic
