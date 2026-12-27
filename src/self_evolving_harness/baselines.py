"""Reference agents that need no model: null, random, and a planner that knows the geometry."""
from __future__ import annotations

import heapq
import math
import random

import numpy as np
import open3d as o3d

from .env import SprayEnv

STANDOFF_M = 0.45
PASS_SPACING_M = 0.35


def run_null(env: SprayEnv, seed: int = 0) -> dict:
    env.reset(seed)
    return env.step({"cmd": "SUBMIT"}, decision_s=0)[2]["score"]


def run_random(env: SprayEnv, seed: int = 0) -> dict:
    rng = random.Random(seed)
    env.reset(seed)
    while not env.done:
        cmd = rng.choice(["L", "R", "T", "B", "F", "BB", "Q", "W", "SPRAY"])
        env.step({"cmd": cmd, "n": rng.randint(1, 5), "deg": rng.uniform(-20, 20),
                  "spray": rng.random() < 0.5}, decision_s=0)
    return env.score()


def _is_free(env: SprayEnv, a, b, margin=0.15) -> bool:
    n = max(2, int(np.linalg.norm(b - a) / 0.05) + 1)
    pts = (a + (b - a) * np.linspace(0, 1, n)[:, None]).astype(np.float32)
    dist = env.sim.scene.compute_distance(o3d.core.Tensor(pts)).numpy()
    return bool(dist.min() > margin)


def find_route(env: SprayEnv, a, b, nodes) -> list[np.ndarray] | None:
    """Shortest collision-free polyline from a to b through `nodes` (visibility graph)."""
    pts = [np.asarray(a, float), np.asarray(b, float), *nodes]
    best, prev, queue, closed = {0: 0.0}, {}, [(0.0, 0)], set()
    while queue:
        cost, i = heapq.heappop(queue)
        if i in closed:
            continue
        closed.add(i)
        if i == 1:
            route = [1]
            while route[-1] in prev:
                route.append(prev[route[-1]])
            return [pts[k] for k in route[::-1][1:]]
        for j in range(1, len(pts)):
            new = cost + float(np.linalg.norm(pts[j] - pts[i]))
            if j not in closed and new < best.get(j, math.inf) and _is_free(env, pts[i], pts[j]):
                best[j], prev[j] = new, i
                heapq.heappush(queue, (new, j))
    return None


def plan_strokes(env: SprayEnv) -> list[tuple]:
    """Parallel strokes over every face, trimmed to the part that is safe to reach."""
    strokes = []
    for f in env.scene.faces:
        width = 2 * np.linalg.norm(f.short)
        n = max(1, math.ceil(width / PASS_SPACING_M - 0.5))
        yaw = math.atan2(f.normal[0], -f.normal[1])  # aim against the normal
        pitch = math.radians(-85 if f.normal[2] > 0.5 else 85 if f.normal[2] < -0.5 else 0)
        for i in range(n):
            mid = f.center + f.normal * STANDOFF_M + f.short * ((2 * i + 1) / n - 1)
            ts = np.linspace(-1, 1, 41)
            free = [_is_free(env, mid + f.long * t, mid + f.long * t) for t in ts]
            run = []
            for t, ok in [*zip(ts, free, strict=True), (None, False)]:
                if ok:
                    run.append(t)
                elif run:
                    if len(run) > 3:
                        strokes.append((mid + f.long * run[0], mid + f.long * run[-1], yaw, pitch))
                    run = []
    return strokes


def run_planner(env: SprayEnv, seed: int = 0) -> dict:
    """Nearest-neighbour coverage with full knowledge of the geometry: a reference, not a rival."""
    env.reset(seed)
    if not env.scene.faces:
        raise ValueError("the planner needs a procedural scene with known faces")
    steel = env.sim.X[env.sim.target]
    lo, hi = steel.min(0) - 0.5, steel.max(0) + 0.5
    nodes = [np.array([x, y, max(z, 0.3)]) for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
             for z in (lo[2], (lo[2] + hi[2]) / 2, hi[2])]
    todo = plan_strokes(env)
    while todo:
        ends = [(np.linalg.norm(p - env.sim.pos), i, flip) for i, s in enumerate(todo)
                for flip, p in enumerate(s[:2])]
        _, i, flip = min(ends)
        a, b, yaw, pitch = todo.pop(i)
        a, b = (b, a) if flip else (a, b)
        route = find_route(env, env.sim.pos, a, nodes)
        if route is None:
            continue
        for p in route:
            env.goto(p, env.sim.yaw, env.sim.pitch)
        env.goto(a, yaw, pitch)
        env.goto(b, yaw, pitch, spray=True)
        if env.done:
            return env.score()
    return env.step({"cmd": "SUBMIT"}, decision_s=0)[2]["score"]


BASELINES = {"null": run_null, "random": run_random, "planner": run_planner}
