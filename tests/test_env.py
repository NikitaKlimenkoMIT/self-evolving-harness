import math

import numpy as np
import pytest

from self_evolving_harness import SCENES, SprayEnv, TaskConfig


@pytest.fixture
def env():
    e = SprayEnv("beam", TaskConfig(images=False))
    e.reset(seed=0)
    return e


def act(env, **action):
    return env.step(action, decision_s=0)


@pytest.mark.parametrize("name", SCENES)
def test_scenes_are_valid(name):
    env = SprayEnv(name, TaskConfig(images=False))
    env.reset()
    assert env.sim.area[env.sim.target].sum() > 1
    for f in env.scene.faces:
        assert f.normal @ f.long == pytest.approx(0)
        assert f.normal @ f.short == pytest.approx(0)


def test_doing_nothing_scores_zero(env):
    _, done, info = act(env, cmd="SUBMIT")
    assert done
    assert info["score"]["total"] == 0


def test_stripe_paints_and_reports_why_it_stopped(env):
    act(env, cmd="APPROACH", dist=0.45)
    obs, done, _ = act(env, cmd="STRIPE", dir="R", max_m=5)
    assert not done
    assert obs["feedback"]["stripe"]["stopped"] == "end of surface"
    assert env.score()["painted"] > 0.05


def test_paint_is_conserved(env):
    act(env, cmd="APPROACH", dist=0.45)
    act(env, cmd="STRIPE", dir="R", max_m=1)
    sim = env.sim
    film_mm3 = (sim.thick * sim.area).sum() * 1000  # um x m2 = 1000 mm3
    assert film_mm3 == pytest.approx(sim.paint_target + sim.paint_floor, rel=1e-6)
    assert film_mm3 < sim.paint_out


def test_plain_move_into_steel_ends_the_episode(env):
    obs, done, info = act(env, cmd="F", n=100)
    assert done and obs["terminated"] == "collision"
    assert info["score"]["terminated"] == "collision"


def test_guarded_move_stops_short(env):
    obs, done, _ = act(env, cmd="MOVE", dir="F", dist=5)
    assert not done
    assert obs["feedback"]["move"]["stopped"] == "obstacle ahead"
    assert obs["distance_m"] == pytest.approx(0.25, abs=0.01)


@pytest.mark.parametrize("bad", [{}, {"cmd": "FLY"}, {"cmd": "L", "n": "many"},
                                 {"cmd": "L", "n": float("inf")}, {"cmd": "SEQ", "moves": [[]]}])
def test_bad_commands_cost_a_turn_but_do_not_crash(env, bad):
    before = env.sim.pos.copy()
    obs, done, _ = env.step(bad, decision_s=0)
    assert not done and obs["feedback"]["ok"] is False
    assert np.allclose(env.sim.pos, before)
    assert env.turn_count == 1


def test_turn_budget():
    env = SprayEnv("beam", TaskConfig(images=False, max_turns=2))
    env.reset()
    act(env, cmd="Q", deg=5)
    _, done, info = act(env, cmd="Q", deg=5)
    assert done and info["score"]["terminated"] == "out_of_turns"


def test_same_seed_same_film():
    films = []
    for images in (False, True):  # rendering must not change the physics
        env = SprayEnv("beam", TaskConfig(images=images))
        env.reset(seed=3)
        act(env, cmd="APPROACH", dist=0.45)
        act(env, cmd="STRIPE", dir="L", max_m=0.5)
        films.append(env.sim.thick.copy())
    assert np.array_equal(*films)


def test_yaw_is_counter_clockwise(env):
    obs, *_ = act(env, cmd="Q", deg=90)
    assert obs["pose"]["yaw_deg"] == 90
    assert np.allclose(env.sim.forward(), [-1, 0, 0], atol=1e-9)
    assert math.isclose(env.rotation_deg, 90)
