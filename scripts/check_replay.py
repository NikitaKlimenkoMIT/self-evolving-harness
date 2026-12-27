"""Replay recorded action logs and compare the film with the recorded one.

    python scripts/check_replay.py SCENE_DIR RUN_DIR [RUN_DIR ...]

RUN_DIR holds actions.jsonl, result.npz and score.json from the original
experiment code; SCENE_DIR is searched for the matching .npz mesh. Used to
confirm that this package reproduces the physics behind results/epochs.json.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from self_evolving_harness import SprayEnv, TaskConfig


def check(scene_dir: Path, run: Path) -> tuple[str, float, bool]:
    recorded = np.load(run / "result.npz")
    mesh = next(scene_dir.rglob(Path(str(recorded["scene"])).name))
    env = SprayEnv(str(mesh), TaskConfig(images=False))
    env.reset(seed=1 if "seed1" in run.parts else 0)
    for line in (run / "actions.jsonl").read_text().splitlines():
        if env.done:
            break
        env.step(json.loads(line)["action"], decision_s=0)
    old = json.loads((run / "score.json").read_text())["score"]
    same_ending = env.terminated == old["terminated"]
    return str(run), float(np.abs(env.sim.thick - recorded["thick"]).max()), same_ending


if __name__ == "__main__":
    scenes, *runs = map(Path, sys.argv[1:])
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(check, [scenes] * len(runs), runs))
    for name, diff, same_ending in results:
        print(f"{name}  max film difference {diff:.1g} um  same ending: {same_ending}")
    print(f"{len(results)} runs, worst difference {max(d for _, d, _ in results):.2g} um, "
          f"{sum(e for *_, e in results)} with the same ending")
