"""The spray-coating task, as seen by an agent holding the gun.

    env = SprayEnv("joint")
    obs = env.reset(seed=0)
    obs, done, info = env.step({"cmd": "STRIPE", "dir": "L", "max_m": 2})
    obs, done, info = env.step({"cmd": "SUBMIT"})
    info["score"]["total"]

The agent sees a gun-camera image, the distance along the spray axis and its own
pose. It never sees film thickness. Actions are JSON-like dicts:

    {"cmd": "L|R|T|B|F|BB", "n": 3, "spray": true}   move n steps of 5 cm
    {"cmd": "Q|W", "deg": 15, "spray": false}        turn left / tilt up
    {"cmd": "SPRAY"}                                 short burst in place
    {"cmd": "SEQ", "moves": [["L", 3], ["Q", 15]], "spray": true}
    {"cmd": "SUBMIT"}

plus tools that use the gun's range finder and stop before obstacles:

    {"cmd": "PROBE"}                                 clearance in six directions
    {"cmd": "APPROACH", "dist": 0.5}                 set the standoff
    {"cmd": "MOVE", "dir": "L", "dist": 2.0}         guarded travel, spray off
    {"cmd": "STRIPE", "dir": "B", "max_m": 3}        guarded spray stroke

Bringing the nozzle within 10 cm of a surface along its direction of travel ends
the episode as a collision; the film painted so far is still scored.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from . import scoring
from .render import gun_view
from .scenes import Scene, load_scene
from .simulator import SprayParams, SpraySimulator

MOVES = ("L", "R", "T", "B", "F", "BB")
Z = np.array([0.0, 0.0, 1.0])


@dataclass
class TaskConfig:
    target_um: float = 150.0
    max_turns: int = 100
    move_step_m: float = 0.05
    burst_s: float = 0.30
    clearance_m: float = 0.10
    battery_wh: float = 500.0
    # Long motions are integrated in pieces; each piece can yield one frame.
    piece_m: float = 0.10
    piece_deg: float = 10.0
    images: bool = True


def default_params() -> SprayParams:
    return SprayParams(parcels_per_slice=600, substeps=2, trail_droplets=120)


class SprayEnv:
    def __init__(self, scene: str | Scene = "joint", config: TaskConfig | None = None,
                 params: SprayParams | None = None, on_frame=None):
        """`on_frame(env)` is called after every motion piece, e.g. to record a video."""
        self.scene = load_scene(scene) if isinstance(scene, str) else scene
        self.cfg = config or TaskConfig()
        self.params = params or default_params()
        self.energy = scoring.EnergyModel()
        self.on_frame = on_frame

    # ------------------------------------------------------------- episode
    def reset(self, seed: int = 0) -> dict:
        self.params.rng_seed = seed
        s = self.scene
        self.sim = SpraySimulator(s, self.params, s.start_pos, math.radians(s.start_yaw_deg),
                                  math.radians(s.start_pitch_deg))
        self.turn_count = 0
        self.decision_s = self.path_m = self.rotation_deg = self.turning = self.spray_s = 0.0
        self.last_dir = None
        self.terminated: str | None = None
        self.path: list[tuple] = []
        self.log: list[dict] = []
        self.frames: list = []
        self._clock = time.perf_counter()
        return self._observe({})

    @property
    def done(self) -> bool:
        return self.terminated is not None

    def step(self, action: dict, decision_s: float | None = None):
        """Run one command. `decision_s` overrides the wall-clock thinking time."""
        if self.done:
            raise RuntimeError("episode is over; call reset()")
        wall = time.perf_counter() - self._clock
        self.decision_s += wall if decision_s is None else decision_s
        self.frames = []
        ok, blocked, feedback = True, False, {}
        try:
            blocked, feedback = self._dispatch(action)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError) as e:
            ok, feedback = False, {"error": f"invalid command: {e}"}
        self.turn_count += 1
        if blocked:
            self.terminated = "collision"
        elif not self.done and self.turn_count >= self.cfg.max_turns:
            self.terminated = "out_of_turns"
        elif not self.done and self.energy.watt_hours(self.usage()) >= self.cfg.battery_wh:
            self.terminated = "battery_empty"
        self.log.append({"turn": self.turn_count, "action": action, "ok": ok, **feedback})
        info = {"score": self.score()} if self.done else {}
        obs = self._observe({"ok": ok, **feedback})
        self._clock = time.perf_counter()
        return obs, self.done, info

    def _dispatch(self, action: dict) -> tuple[bool, dict]:
        cmd = str(action["cmd"]).upper()
        spray = bool(action.get("spray", False))
        if cmd == "SEQ":
            for name, *value in action["moves"]:
                if self._primitive(str(name).upper(), float(value[0]) if value else 1.0, spray):
                    return True, {}
            return False, {}
        if cmd == "PROBE":
            return False, {"probe": self._probe()}
        if cmd == "APPROACH":
            return self._approach(float(action.get("dist", 0.5))), {}
        if cmd == "MOVE":
            blocked, result = self._guarded_move(str(action["dir"]).upper(),
                                                 float(action.get("dist", 1.0)))
            return blocked, {"move": result}
        if cmd == "STRIPE":
            blocked, result = self._stripe(str(action["dir"]).upper(),
                                           float(action.get("max_m", 3.0)))
            return blocked, {"stripe": result}
        if cmd == "SUBMIT":
            self.terminated = "submitted"
            return False, {}
        value = action.get("deg", 0) if cmd in ("Q", "W") else action.get("n", 1)
        return self._primitive(cmd, float(value), spray), {}

    def _primitive(self, cmd: str, value: float, spray: bool) -> bool:
        if not math.isfinite(value):
            raise ValueError("value must be finite")
        if cmd in MOVES:
            return self._translate(self._direction(cmd), max(0.0, value) * self.cfg.move_step_m,
                                   spray)
        if cmd in ("Q", "W"):
            self._rotate(cmd, value, spray)
        elif cmd == "SPRAY":
            self._burst()
        else:
            raise ValueError(f"unknown command {cmd!r}")
        return False

    # -------------------------------------------------------------- motion
    def _direction(self, cmd: str) -> np.ndarray:
        fwd, right = self.sim.forward(), self.sim.right()
        return {"L": -right, "R": right, "T": Z, "B": -Z, "F": fwd, "BB": -fwd}[cmd]

    def _translate(self, direction: np.ndarray, dist: float, spray: bool) -> bool:
        """Move `dist` along a unit vector; True if a surface cut the move short."""
        hit = self.sim.ray(direction)
        blocked = hit is not None and hit - self.cfg.clearance_m < dist
        if blocked:
            dist = max(0.0, hit - self.cfg.clearance_m)
        if dist <= 1e-6:
            return blocked
        if self.last_dir is not None:
            self.turning += 1 - float(self.last_dir @ direction)
        self.last_dir = direction
        self.path_m += dist
        start, yaw, pitch = self.sim.pos.copy(), self.sim.yaw, self.sim.pitch
        n = max(1, math.ceil(dist / self.cfg.piece_m))
        self._run([(start + direction * dist * j / n, yaw, pitch) for j in range(1, n + 1)], spray)
        self.path.append((start, self.sim.pos.copy(), spray))
        return blocked

    def _rotate(self, cmd: str, deg: float, spray: bool):
        sim = self.sim
        yaw, pitch, limit = sim.yaw, sim.pitch, math.radians(85)
        if cmd == "Q":
            d_yaw, d_pitch = math.radians(deg), 0.0
        else:
            d_yaw, d_pitch = 0.0, max(-limit, min(limit, pitch + math.radians(deg))) - pitch
        span = math.degrees(abs(d_yaw) + abs(d_pitch))
        self.rotation_deg += span
        n = max(1, math.ceil(span / self.cfg.piece_deg))
        self._run([(sim.pos, yaw + d_yaw * j / n, pitch + d_pitch * j / n)
                   for j in range(1, n + 1)], spray)

    def _run(self, poses, spray: bool):
        t0 = self.sim.t
        self.sim.spraying = spray
        for pose in poses:
            self.sim.move_to(*pose)
            self._frame()
        self.sim.spraying = False
        if spray:
            self.spray_s += self.sim.t - t0

    def _hold(self, seconds: float, spray: bool):
        self.sim.spraying = spray
        self.sim._advance(self.sim.pos.copy(), self.sim.yaw, self.sim.pitch, seconds)
        self.sim.spraying = False
        self._frame()

    def _burst(self):
        self._hold(self.cfg.burst_s, True)
        self.spray_s += self.cfg.burst_s

    def _frame(self):
        if self.cfg.images:
            self.frames.append(gun_view(self.sim))
        if self.on_frame:
            self.on_frame(self)

    # --------------------------------------------------------------- tools
    def _probe(self) -> dict:
        names = {"ahead": "F", "behind": "BB", "left": "L", "right": "R", "up": "T", "down": "B"}
        hits = {k: self.sim.ray(self._direction(v), 10.0) for k, v in names.items()}
        self._hold(0.5, False)
        return {k: None if v is None else round(v, 2) for k, v in hits.items()}

    def _approach(self, dist: float) -> bool:
        hit = self.sim.ray(self.sim.forward(), 8.0)
        if hit is None or abs(hit - dist) < 0.02:
            return False
        sign = 1 if hit > dist else -1
        return self._translate(sign * self.sim.forward(), abs(hit - dist), False)

    def _guarded_move(self, direction: str, dist: float) -> tuple[bool, dict]:
        vec = self._direction(direction)
        hit = self.sim.ray(vec)
        allowed = dist if hit is None else min(dist, hit - self.cfg.clearance_m - 0.15)
        allowed = max(0.0, allowed)
        full = allowed >= dist - 1e-6
        result = {"moved_m": round(allowed, 2),
                  "stopped": "full distance" if full else "obstacle ahead"}
        return (allowed > 1e-3 and self._translate(vec, allowed, False)), result

    def _stripe(self, direction: str, max_m: float) -> tuple[bool, dict]:
        """Spray along the face ahead until it ends or something is in the way."""
        if direction not in ("L", "R", "T", "B"):
            raise ValueError("STRIPE needs dir L, R, T or B")
        vec, piece = self._direction(direction), 0.1
        travelled, off, stopped = 0.0, 0, "max length"
        while travelled < max_m - 1e-6:
            ahead = self.sim.ray(vec)
            if ahead is not None and ahead < piece + self.cfg.clearance_m + 0.15:
                stopped = "obstacle ahead"
                break
            face = self.sim.ray(self.sim.forward())
            if face is not None and face < 0.3:
                stopped = "too close to the surface"
                break
            on = face is not None and face < 0.9
            off = 0 if on else off + 1
            if off >= 2:
                stopped = "end of surface"
                break
            if self._translate(vec, piece, on):
                return True, {"length_m": round(travelled, 2), "stopped": "collision"}
            travelled += piece
        return False, {"length_m": round(travelled, 2), "stopped": stopped}

    def goto(self, pos, yaw: float, pitch: float, spray: bool = False) -> bool:
        """Absolute move for scripted planners. Not reachable through `step`."""
        delta = np.asarray(pos, float) - self.sim.pos
        dist = float(np.linalg.norm(delta))
        blocked = dist > 1e-9 and self._translate(delta / dist, dist, spray)
        d_yaw = (yaw - self.sim.yaw + math.pi) % (2 * math.pi) - math.pi
        for cmd, delta in (("Q", d_yaw), ("W", pitch - self.sim.pitch)):
            if abs(delta) > 1e-6:
                self._rotate(cmd, math.degrees(delta), False)
        if blocked:
            self.terminated = "collision"
        return blocked

    # ------------------------------------------------- observation, score
    def _observe(self, feedback: dict) -> dict:
        sim = self.sim
        dist = sim.ray(sim.forward(), 10.0)
        x, y, z = (round(float(v), 3) for v in sim.pos)
        return {
            "image": gun_view(sim) if self.cfg.images else None,
            "frames": self.frames,
            "distance_m": None if dist is None else round(dist, 3),
            "pose": {"x": x, "y": y, "z": z, "yaw_deg": round(math.degrees(sim.yaw), 1),
                     "pitch_deg": round(math.degrees(sim.pitch), 1)},
            "turns_left": self.cfg.max_turns - self.turn_count,
            "paint_ml": round(sim.paint_out / 1000, 1),
            "feedback": feedback,
            "terminated": self.terminated,
        }

    def usage(self) -> scoring.Usage:
        s = self.sim
        return scoring.Usage(s.t, self.decision_s, self.path_m, self.rotation_deg, self.turning,
                             self.spray_s, s.paint_out / 1000, s.paint_target / 1000)

    def score(self) -> dict:
        s = self.sim
        result = scoring.score(s.thick[s.target], s.area[s.target], self.usage(),
                               target_um=self.cfg.target_um, speed_m_s=self.params.speed_m_s,
                               half_angle_deg=self.params.half_angle_deg, energy=self.energy)
        return {**result, "terminated": self.terminated, "turns": self.turn_count}
