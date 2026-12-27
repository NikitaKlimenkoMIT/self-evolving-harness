"""Steel parts to coat: procedural geometry, plus a loader for .npz meshes.

A scene is a triangle mesh whose vertices are either steel (to coat) or floor
(must stay clean). Procedural parts also list their paintable faces, which only
the scripted reference planner may use. Agents never see them.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

EDGE_M = 0.03  # mesh resolution: film thickness is stored per vertex


@dataclass(frozen=True)
class Face:
    """A flat rectangle to paint: centre, outward normal, and the long and short half-axes."""

    center: np.ndarray
    normal: np.ndarray
    long: np.ndarray
    short: np.ndarray


@dataclass
class Scene:
    name: str
    vertices: np.ndarray
    triangles: np.ndarray
    is_floor: np.ndarray
    start_pos: tuple[float, float, float]
    start_yaw_deg: float = 0.0
    start_pitch_deg: float = 0.0
    faces: list[Face] = field(default_factory=list)


class _Builder:
    def __init__(self):
        self.verts, self.tris, self.floor, self.faces = [], [], [], []
        self.count = 0

    def rect(self, center, u, v, floor=False):
        """Add a gridded rectangle with half-axes u and v."""
        center, u, v = (np.asarray(a, float) for a in (center, u, v))
        edge = 0.15 if floor else EDGE_M
        nu, nv = (max(1, int(np.ceil(2 * np.linalg.norm(a) / edge))) for a in (u, v))
        gu, gv = np.meshgrid(np.linspace(-1, 1, nu + 1), np.linspace(-1, 1, nv + 1), indexing="ij")
        pts = center + gu.reshape(-1, 1) * u + gv.reshape(-1, 1) * v
        idx = np.arange(len(pts)).reshape(nu + 1, nv + 1) + self.count
        a, b, c, d = idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]
        self.tris += [np.stack(t, -1).reshape(-1, 3) for t in ([a, b, c], [a, c, d])]
        self.verts.append(pts)
        self.floor.append(np.full(len(pts), floor))
        self.count += len(pts)

    def box(self, center, size):
        center, half = np.asarray(center, float), np.asarray(size, float) / 2
        axes = np.diag(half)
        for i in range(3):
            j, k = (i + 1) % 3, (i + 2) % 3
            for sign in (1, -1):
                self.rect(center + sign * axes[i], axes[j] * sign, axes[k])

    def i_member(self, center, length, axis, depth=0.5, width=0.3, plate=0.02):
        """An I-section along 'x', 'y' or 'z'. Beams have their web vertical."""
        center = np.asarray(center, float)
        a = np.eye(3)["xyz".index(axis)]
        d = np.eye(3)[2] if axis != "z" else np.eye(3)[0]  # web depth direction
        w = np.abs(np.cross(a, d))                          # flange width direction

        def size(along, deep, wide):
            return along * a + deep * d + wide * w

        self.box(center, size(length, depth - 2 * plate, plate))
        for s in (1, -1):
            self.box(center + s * (depth - plate) / 2 * d, size(length, plate, width))
            self._face(center + s * depth / 2 * d, s * d, a * length / 2, w * width / 2)
            self._face(center + s * plate / 2 * w, s * w, a * length / 2, d * (depth / 2 - plate))

    def _face(self, center, normal, long, short):
        self.faces.append(Face(*(np.asarray(x, float) for x in (center, normal, long, short))))

    def build(self, name, start_pos, start_yaw_deg=0.0) -> Scene:
        return Scene(name, np.concatenate(self.verts), np.concatenate(self.tris),
                     np.concatenate(self.floor), start_pos, start_yaw_deg, faces=self.faces)


def _with_floor() -> _Builder:
    b = _Builder()
    b.rect((0, 0, 0), (3, 0, 0), (0, 3, 0), floor=True)
    return b


def beam() -> Scene:
    b = _with_floor()
    b.i_member((0, 0, 1.6), 2.4, "x")
    return b.build("beam", (0, -1.6, 1.6))


def column() -> Scene:
    b = _with_floor()
    b.i_member((0, 0, 1.6), 2.2, "z", depth=0.4)
    return b.build("column", (0, -1.6, 1.6))


def joint() -> Scene:
    """A beam framing into a column."""
    b = _with_floor()
    b.i_member((0, 0, 1.6), 2.4, "z", depth=0.4)
    b.i_member((1.2, 0, 1.7), 2.0, "x")
    return b.build("joint", (1.0, -1.6, 1.7))


def cross() -> Scene:
    """Two beams crossing: every sideways pass runs into the other beam."""
    b = _with_floor()
    b.i_member((0, 0, 1.6), 2.8, "x")
    for s in (1, -1):
        b.i_member((0, s * 0.77, 1.6), 1.24, "y")
    return b.build("cross", (0.8, -1.6, 1.6))


SCENES: dict[str, Callable[[], Scene]] = {f.__name__: f for f in (beam, column, joint, cross)}


def load_scene(name_or_path: str) -> Scene:
    """Build a named part, or load a mesh with arrays X, tris, obj and start."""
    if name_or_path in SCENES:
        return SCENES[name_or_path]()
    if not str(name_or_path).endswith(".npz"):
        raise ValueError(f"unknown scene {name_or_path!r}; use one of {sorted(SCENES)} or an .npz")
    with np.load(name_or_path) as d:
        x, y, z, yaw, pitch = (float(v) for v in d["start"])
        return Scene(str(name_or_path), d["X"].astype(float), d["tris"].astype(np.int64),
                     d["obj"] == 1, (x, y, z), yaw, pitch)
