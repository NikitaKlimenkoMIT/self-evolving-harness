"""Command line: run an agent on one or more parts and print the scores."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .baselines import BASELINES
from .env import SprayEnv, TaskConfig
from .scenes import SCENES


def main(argv=None):
    ap = argparse.ArgumentParser(prog="harness", description=__doc__)
    ap.add_argument("agent", choices=[*BASELINES, "llm"])
    ap.add_argument("--scenes", nargs="+", default=list(SCENES), help="part names or .npz files")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--turns", type=int, default=100)
    ap.add_argument("--out", type=Path, help="write results as JSON")
    ap.add_argument("--model", help="model name (llm only)")
    ap.add_argument("--prompt", type=Path, default=Path("prompts/epoch_6.md"))
    ap.add_argument("--effort", default="medium")
    a = ap.parse_args(argv)
    if a.agent == "llm" and not a.model:
        ap.error("llm needs --model")

    rows = []
    print(f"{'part':10s} {'seed':>4s} {'score':>6s} {'quality':>8s} {'painted':>8s}  ended by")
    for scene in a.scenes:
        env = SprayEnv(scene, TaskConfig(max_turns=a.turns, images=a.agent == "llm"))
        for seed in range(a.seeds):
            if a.agent == "llm":
                from .llm_agent import run_llm
                result = run_llm(env, a.model, a.prompt, seed, a.effort)
            else:
                result = {"score": BASELINES[a.agent](env, seed)}
            s = result["score"]
            rows.append({"agent": a.agent, "scene": scene, "seed": seed, **result})
            print(f"{Path(scene).stem:10s} {seed:4d} {s['total']:6.3f} {s['quality']:8.3f} "
                  f"{s['painted']:8.1%}  {s['terminated']}", flush=True)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
