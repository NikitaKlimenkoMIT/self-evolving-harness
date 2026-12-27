"""Droplet-level spray simulator: numpy physics with batched Embree ray casting.

Each sub-step emits N parcels with a beta-profile direction and a log-normal
diameter. Parcels feel Stokes drag towards a decaying free jet, plus gravity
(exact exponential update). Every flight segment is ray cast against the scene.
On a hit, impaction efficiency (Stk / (Stk + Stk_crit))^2 decides whether a
parcel lands or is carried off as mist; landed parcels stick or rebound. Stuck
volume is splatted onto the hit triangle's vertices as film thickness (um).
"""
import math
from dataclasses import dataclass

import numpy as np
import open3d as o3d

from .scenes import Scene

G = np.array([0.0, 0.0, -9.81])


@dataclass
class SprayParams:
    Q0_mm3_s: float = 40000.0
    beta: float = 2.0
    half_angle_deg: float = 25.0
    parcels_per_slice: int = 1000
    exit_speed_m_s: float = 30.0
    jet_speed_m_s: float = 18.0
    jet_ref_m: float = 0.10
    d_median_um: float = 80.0
    d_sigma: float = 0.5
    rho_paint: float = 1300.0
    mu_air: float = 1.8e-5
    stk_crit: float = 0.25
    p_stick: float = 0.9
    restitution: float = 0.3
    flight_dt_s: float = 0.004
    max_flight_s: float = 0.10     # still airborne after this -> counted as lost mist
    rot_step_deg: float = 2.0
    speed_m_s: float = 0.35
    wait_s: float = 0.06
    substeps: int = 4
    max_substep_s: float = 0.03    # long moves get more sub-steps so strokes stay continuous
    rng_seed: int = 0
    trail_droplets: int = 250      # droplets whose paths are kept for replay


def forward_vec(yaw, pitch):
    cp = math.cos(pitch)
    return np.array([-math.sin(yaw) * cp, math.cos(yaw) * cp, math.sin(pitch)])


def right_vec(yaw):
    return np.array([math.cos(yaw), math.sin(yaw), 0.0])


class SpraySimulator:
    def __init__(self, scene: Scene, params: SprayParams | None = None, pos=(0, 0, 0),
                 yaw=0.0, pitch=0.0):
        self.p = params or SprayParams()
        self.X = scene.vertices.astype(np.float64)
        self.tris = scene.triangles.astype(np.int64)
        self.is_floor = scene.is_floor
        self.target = ~scene.is_floor

        A, B, C = (self.X[self.tris[:, k]] for k in range(3))
        tri_area = 0.5 * np.linalg.norm(np.cross(B - A, C - A), axis=1)
        self.area = np.zeros(len(self.X))
        for k in range(3):
            self.area += np.bincount(self.tris[:, k], tri_area / 3, minlength=len(self.X))
        self.lo, self.hi = self.X.min(0) - 1.0, self.X.max(0) + 1.0

        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.core.Tensor(self.X.astype(np.float32)),
                                 o3d.core.Tensor(self.tris.astype(np.uint32)))
        self.reset(pos, yaw, pitch)

    # ------------------------------------------------------------------ API
    def reset(self, pos=(0, 0, 0), yaw=0.0, pitch=0.0):
        self.pos = np.array(pos, dtype=float)
        self.yaw, self.pitch = float(yaw), float(pitch)
        self.spraying = False
        self.thick = np.zeros(len(self.X))
        self.rng = np.random.default_rng(self.p.rng_seed)
        self.t = 0.0
        self.paint_out = self.paint_target = self.paint_floor = 0.0
        self.trails = None

    def forward(self):
        return forward_vec(self.yaw, self.pitch)

    def right(self):
        return right_vec(self.yaw)

    def move_to(self, pos, yaw, pitch):
        """Continuous action: go to an absolute pose in one step."""
        p = self.p
        pos = np.asarray(pos, float)
        pitch = max(-math.radians(85), min(math.radians(85), pitch))
        rate = math.radians(p.rot_step_deg) / p.wait_s
        dur = max(np.linalg.norm(pos - self.pos) / p.speed_m_s,
                  abs(yaw - self.yaw) / rate, abs(pitch - self.pitch) / rate, 1e-3)
        return self._advance(pos, yaw, pitch, dur)

    def _advance(self, pos1, yaw1, pitch1, dur):
        p = self.p
        self.trails = None
        if self.spraying:
            S = max(p.substeps, math.ceil(dur / p.max_substep_s))
            f = (np.arange(S) + 0.5) / S
            noz = self.pos + (pos1 - self.pos) * f[:, None]
            yaws = self.yaw + (yaw1 - self.yaw) * f
            pits = self.pitch + (pitch1 - self.pitch) * f
            cp = np.cos(pits)
            axes = np.stack([-np.sin(yaws) * cp, np.cos(yaws) * cp, np.sin(pits)], 1)
            self._deposit(noz, axes, dur / S)
        self.pos, self.yaw, self.pitch = pos1, yaw1, pitch1
        self.t += dur

    # -------------------------------------------------------------- physics
    def _deposit(self, nozzles, axes, dt):
        """All sub-steps of one action are emitted and flown as a single batch
        (each parcel keeps its own sub-step nozzle pose)."""
        p, rng = self.p, self.rng
        S, n = len(nozzles), p.parcels_per_slice
        N = S * n
        vol_each = p.Q0_mm3_s * dt / n
        self.paint_out += vol_each * N

        sid = np.repeat(np.arange(S), n)
        noz, ax = nozzles[sid], axes[sid]
        z = np.array([0, 0, 1.0])
        e1 = np.cross(axes, z)
        bad = np.einsum("ij,ij->i", e1, e1) < 1e-12
        e1[bad] = np.cross(axes[bad], [1.0, 0, 0])
        e1 /= np.sqrt(np.einsum("ij,ij->i", e1, e1))[:, None]
        e2 = np.cross(axes, e1)
        e1, e2 = e1[sid], e2[sid]
        tan_t = math.tan(math.radians(p.half_angle_deg))
        s = np.sqrt(1 - (1 - rng.random(N)) ** (1 / p.beta))
        phi = rng.random(N) * 2 * math.pi
        dirs = ax + (tan_t * s)[:, None] * (np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2)
        dirs /= np.sqrt(np.einsum("ij,ij->i", dirs, dirs))[:, None]
        d_m = p.d_median_um * 1e-6 * np.exp(p.d_sigma * rng.standard_normal(N))
        tau = p.rho_paint * d_m ** 2 / (18 * p.mu_air)

        # live (compacted) state
        P = noz + dirs * 0.005
        V = dirs * p.exit_speed_m_s
        ids = np.arange(N)
        K = min(p.trail_droplets, n)
        kstart = (S - 1) * n                    # trails: droplets of the last sub-step
        trail_buf = np.full((int(p.max_flight_s / p.flight_dt_s) + 2, K, 3), np.nan, np.float32)
        trail_buf[0] = P[kstart:kstart + K]
        hit_tri, hit_uv = [], []
        cos_edge = math.radians(p.half_angle_deg) * 1.3
        h = p.flight_dt_s
        it = 0
        while ids.size and it * h < p.max_flight_s:
            it += 1
            nz, axl, ti = noz[ids], ax[ids], tau[ids]
            dv = P - nz
            dist = np.sqrt(np.einsum("ij,ij->i", dv, dv)) + 1e-9
            ang = np.arccos(np.clip(np.einsum("ij,ij->i", dv, axl) / dist, -1, 1))
            fade = np.clip(1 - (ang / cos_edge) ** 2, 0, 1)
            U = dv * (p.jet_speed_m_s * np.minimum(1, p.jet_ref_m / dist) * fade / dist)[:, None]
            k = np.exp(-h / ti)[:, None]
            gt = G * ti[:, None]
            Vn = U + gt + (V - U - gt) * k
            seg = 0.5 * (V + Vn) * h
            L = np.sqrt(np.einsum("ij,ij->i", seg, seg)) + 1e-12
            dirn = seg / L[:, None]
            rays = np.concatenate([P, dirn], 1).astype(np.float32)
            r = self.scene.cast_rays(o3d.core.Tensor(rays))
            thit = r["t_hit"].numpy()
            Pn = P + seg
            keep = np.ones(ids.size, bool)
            hj = np.nonzero(thit <= L)[0]
            if hj.size:
                tri = r["primitive_ids"].numpy()[hj].astype(np.int64)
                uv = r["primitive_uvs"].numpy()[hj]
                loc = P[hj] + dirn[hj] * thit[hj, None]
                dl = loc - nz[hj]
                Ljet = np.maximum(np.sqrt(np.einsum("ij,ij->i", dl, dl)) * tan_t, 0.01)
                vh = Vn[hj]
                stk = ti[hj] * np.sqrt(np.einsum("ij,ij->i", vh, vh)) / Ljet
                impact = rng.random(hj.size) < (stk / (stk + p.stk_crit)) ** 2
                stick = impact & (rng.random(hj.size) < p.p_stick)
                bounce = impact & ~stick
                hit_tri.append(tri[stick])
                hit_uv.append(uv[stick])
                keep[hj[~bounce]] = False           # stuck, or deflected as mist
                Pn[hj[~bounce]] = loc[~bounce]
                if bounce.any():
                    b = hj[bounce]
                    nb = r["primitive_normals"].numpy()[b].astype(np.float64)
                    v = Vn[b]
                    vn = np.einsum("ij,ij->i", v, nb)
                    nb *= np.where(vn > 0, -1.0, 1.0)[:, None]
                    vn = np.einsum("ij,ij->i", v, nb)
                    Vn[b] = p.restitution * (v - 2 * vn[:, None] * nb)
                    Pn[b] = loc[bounce] + nb * 1e-4
            # trails (before compaction, by original id)
            tk = (ids >= kstart) & (ids < kstart + K)
            if tk.any():
                trail_buf[it, ids[tk] - kstart] = Pn[tk]
            keep &= ~((Pn < self.lo) | (Pn > self.hi)).any(1)
            P, V, ids = Pn[keep], Vn[keep], ids[keep]

        self.trails = trail_buf[:it + 1]
        if not hit_tri:
            return
        tri = np.concatenate(hit_tri)
        if tri.size == 0:
            return
        uv = np.concatenate(hit_uv).astype(np.float64)
        W = np.stack([1 - uv[:, 0] - uv[:, 1], uv[:, 0], uv[:, 1]], 1).clip(0, 1)
        W /= W.sum(1, keepdims=True)
        verts = self.tris[tri]
        vol = np.bincount(verts.ravel(), (W * vol_each).ravel(), minlength=len(self.X))
        self.thick += np.divide(vol * 1000.0, self.area * 1e6, out=np.zeros_like(vol),
                                where=self.area > 0)
        self.paint_target += vol[self.target].sum()
        self.paint_floor += vol[~self.target].sum()

    # -------------------------------------------------------------- sensing
    def ray(self, direction, max_dist=math.inf):
        """Distance to the first surface along `direction`, or None."""
        ray = np.concatenate([self.pos, direction])[None].astype(np.float32)
        t = float(self.scene.cast_rays(o3d.core.Tensor(ray))["t_hit"].numpy()[0])
        return t if np.isfinite(t) and t <= max_dist else None
