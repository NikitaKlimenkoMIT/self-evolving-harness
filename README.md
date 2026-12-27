# Self-Evolving Harness

An AI agent is a model plus a harness: the prompt, instructions and tools around it. This project
keeps the model fixed and improves only the harness, one round at a time, by learning from the
agent's own mistakes.

The agent's job is to spray-paint steel structures in a physics simulator, seeing only through a
camera on the spray gun.

![The same model on the same part, before and after](docs/assets/before_after.gif)

*The same model on the same part. **Left:** with a plain prompt, it crashes on turn 3. **Right:**
after six rounds of harness changes, it uses all 100 turns and paints about half of the part. This
part improved the most; [results on the others](#results) were more mixed.*

**In short:** crashes fell from 15 of 18 runs to none. Painting improved on the parts used for
learning, but not clearly on new ones.

## How it works

![The actor agent runs in the simulator; the evaluator agent reads the trace and updates the prompt and skills](docs/assets/diagram.png)

1. The **actor agent** paints nine steel parts in the simulator, guided by its prompt and skills. It
   sees only the gun camera.
2. Every action is saved in a trace.
3. The **evaluator agent** studies the traces from five of the parts, the training parts. It has full
   access to the simulator, so it can see what the actor could not.
4. It updates the prompt and skills, and the next round begins.

The other four parts are held out, to test whether the changes work on unfamiliar shapes.

| Training parts | Held-out parts |
|---|---|
| ![Training parts](docs/assets/parts_train.png) | ![Held-out parts](docs/assets/parts_test.png) |

In the final version, the skills are tools the actor can call, such as "paint a stripe until the
surface ends". The evaluator is a coding agent. Its step is not automated in this repo: it ran in a
separate session, with a person in the loop.

## How the harness changed

| Round | What was added | Runs that crashed |
|---|---|---|
| 0 | Plain prompt: the rules, controls and scoring | 15 of 18 |
| 1 | A rule: never move more than 1 m without looking | 8 of 9 |
| 2 | A rule: look in the direction of travel before moving | 4 of 9 |
| 3 | A step-by-step painting procedure | 1 of 9 |
| 4 | Advice to spend fewer turns looking around | 4 of 9 |
| 5 | Tools for measuring, approaching and painting a stripe | 6 of 9 |
| 6 | A travel tool that stops before obstacles | **0 of 18** |

Written rules helped, but they were fragile: when round 4 asked for more speed, crashes came back.
What finally worked was moving the safety check out of the prompt and into a tool.

Every version is in [`prompts/`](prompts). The model was `gpt-6.1-terra` throughout.

## Results

![Baseline compared with the evolved harness](docs/assets/baseline_vs_harness.png)

*Baseline is the plain prompt (round 0); "with harness" is round 6. Bars are averages, and dots are
the two repeats.*

**What improved**

- **Crashes disappeared**, on both the training and the held-out parts.
- **Training scores rose** from 0.062 to 0.098. Most of the gain comes from one part,
  `interior_cross`; without it, the gain is 13%.

**What did not**

- **Held-out scores did not clearly improve.** They went from 0.086 to 0.099, which is less than the
  variation between repeated runs.
- **Scores are still low.** A perfect coat would score close to 1. The agent now survives, but it
  leaves most of the steel bare on most parts.

**Round by round, and part by part**

![Crashes by round, and score per part](docs/assets/results.png)

**Keep in mind**

- **The last two rounds ran with a bug.** The tools reported back, for example how far a stripe went
  and why it stopped, but those reports never reached the model. The bug is now fixed and
  [tested](tests/test_llm_agent.py), but the experiment has not been repeated, so all results are
  from before the fix.
- Rounds 0 and 6 were run twice on each part, and the other rounds once.
- The round 6 prompt mentions a crash count that includes held-out runs, so a little test information
  leaked into it.

## Why the task is hard

- **Thickness is invisible.** Thin and thick paint look the same, so the agent has to remember where
  it has sprayed.
- **The camera points forward, but the gun moves sideways.** The agent often cannot see what it is
  about to hit.
- **One crash ends the run.**
- **Too much paint is as bad as too little.**

## The simulator

![Droplet simulation, with the gun camera on the right](docs/assets/droplets.gif)

The simulator follows individual paint droplets. Each one slows down in the air, drifts, falls, and
then sticks, bounces or blows away. Paint that sticks builds up into a coat with a measurable
thickness. It runs on an ordinary laptop, with no GPU.

Each run gets one score:

```
score = quality × time^0.25 × cost^0.25
```

- **Quality:** how close the coat is to the 150 µm target, over the whole surface.
- **Time:** robot movement plus the agent's thinking time.
- **Cost:** wasted paint and battery use.

Quality matters most: a run that paints nothing scores zero, however fast it was.

## Scripted planner

![The scripted planner painting two crossing beams](docs/assets/planner_cross.gif)

For reference, the repo includes a planner that knows the exact shape of the part, which the agent
never does. It scores 0.23 to 0.30 on four simple built-in parts, where random movement scores almost
zero. These are not the parts used in the experiment, so the scores cannot be compared with the
agent's.

## Try it

```bash
pip install -e ".[dev]"
harness planner                # run the scripted planner
python scripts/record_demo.py  # record the planner GIF
pytest                         # run the tests
```

On a Linux machine without a display, Open3D also needs `apt-get install libegl1 libgl1 libgomp1`.

To run the agent, set `OPENAI_API_KEY`. This uses paid API calls.

```bash
pip install -e ".[llm]"
harness llm --model gpt-6.1-terra --prompt prompts/epoch_6.md --scenes scenes/test/*.npz
```

To connect a different agent:

```python
from self_evolving_harness import SprayEnv

env = SprayEnv("joint")
obs = env.reset(seed=0)      # camera image, distance to the surface, gun position
obs, done, info = env.step({"cmd": "APPROACH", "dist": 0.45})
obs, done, info = env.step({"cmd": "STRIPE", "dir": "R", "max_m": 2})
print(obs["feedback"])       # how far the stripe went, and why it stopped
```

## What is in the repo

| Path | Contents |
|---|---|
| [`prompts/`](prompts) | Every version of the harness prompt |
| [`results/`](results) | The score of every run |
| [`scenes/`](scenes) | The nine steel parts, split into training and held-out |
| [`env.py`](src/self_evolving_harness/env.py) | The task: actions, tools and crashes |
| [`llm_agent.py`](src/self_evolving_harness/llm_agent.py) | The loop that runs the model |
| [`simulator.py`](src/self_evolving_harness/simulator.py) | The paint physics |
| [`scoring.py`](src/self_evolving_harness/scoring.py) | The scoring formula |
| [`baselines.py`](src/self_evolving_harness/baselines.py) | The scripted planner and random agent |

The code was cleaned up after the experiment. All 36 recorded runs from rounds 0 and 6 give the same
result in the new version ([`check_replay.py`](scripts/check_replay.py)). The first two GIFs were
rendered in Blender, and that rendering code is not included.

## Next steps

1. Repeat round 6 with the bug fixed, and with more runs per part.
2. Give the agent a map of what it has already painted.
3. Run the agent and the planner on the same parts.

## License

The code is released under the [MIT License](LICENSE). The meshes in `scenes/` were cut from
third-party 3D models and are not covered by it.
