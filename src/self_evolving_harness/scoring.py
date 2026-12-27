"""Scoring: coating quality, discounted by time and cost.

    total = Q * S_time^0.25 * S_cost^0.25

Q is an area-weighted penalty on film thickness, so an agent that does nothing
scores exactly 0 however fast and cheap it was.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Usage:
    """What an episode consumed."""

    robot_s: float
    decision_s: float
    path_m: float
    rotation_deg: float
    turn: float          # sum of (1 - cos angle) between consecutive move directions
    spray_s: float
    paint_out_ml: float
    paint_on_steel_ml: float


@dataclass(frozen=True)
class EnergyModel:
    base_w: float = 120.0
    pump_w: float = 350.0
    move_j_per_m: float = 250.0
    rotate_j_per_deg: float = 2.0
    turn_j: float = 300.0

    def watt_hours(self, u: Usage) -> float:
        joules = (self.base_w * (u.robot_s + u.decision_s) + self.move_j_per_m * u.path_m
                  + self.rotate_j_per_deg * u.rotation_deg + self.turn_j * u.turn
                  + self.pump_w * u.spray_s)
        return joules / 3600


def thickness_loss(tau: np.ndarray) -> np.ndarray:
    """0 on target (tau = 1), 1 at half or at double the target thickness."""
    sigma = np.where(tau < 1, 0.5, 1.0)
    return np.minimum(1.0, ((tau - 1) / sigma) ** 2)


def score(thickness_um, area, usage: Usage, *, target_um=150.0, half_angle_deg=25.0,
          speed_m_s=0.35, energy: EnergyModel | None = None) -> dict:
    """Score the film on the steel vertices (`area` = steel area per vertex, m2)."""
    energy = energy or EnergyModel()
    total_area = float(area.sum())
    tau = thickness_um / target_um
    quality = 1 - float((area * thickness_loss(tau)).sum()) / total_area

    # Reference: an ideal raster at 0.4 m whose passes are one footprint radius apart.
    radius = 0.4 * math.tan(math.radians(half_angle_deg))
    t_ref = total_area / (radius * speed_m_s)
    s_time = t_ref / (t_ref + usage.robot_s + usage.decision_s)

    ideal_ml = total_area * target_um  # 1 m2 x 1 um = 1 mL
    e_ref = ((energy.base_w + energy.pump_w) * t_ref
             + energy.move_j_per_m * t_ref * speed_m_s) / 3600
    waste_ml = usage.paint_out_ml - usage.paint_on_steel_ml
    s_cost = 1 / (1 + 0.5 * (waste_ml / ideal_ml + energy.watt_hours(usage) / e_ref))

    def share(mask):
        return round(float(area[mask].sum()) / total_area, 4)

    result = {
        "total": round(quality * s_time**0.25 * s_cost**0.25, 4),
        "quality": round(quality, 4),
        "s_time": round(s_time, 4),
        "s_cost": round(s_cost, 4),
        "painted": share(tau >= 0.1),
        "on_target": share((tau >= 0.8) & (tau <= 1.2)),
        "too_thin": share((tau >= 0.1) & (tau < 0.8)),
        "too_thick": share(tau > 1.2),
        "area_m2": round(total_area, 2),
        "robot_s": round(usage.robot_s, 1),
        "waste_ml": round(waste_ml, 1),
    }
    return {k: float(v) for k, v in result.items()}
