# Self-Evolving Harness

**How much better can an agent get if the model stays frozen and only its harness evolves?**

The harness is everything around the model: its prompt, its playbook and its tools. In each round
the agent attempts a set of tasks, a coding agent reads the transcripts, and the lessons become the
next version of the harness.

The test task is physical and unforgiving: spray-painting steel structures in a droplet-level
simulator, seeing only through a camera on the gun.

![The same model on the same part, before and after](docs/assets/before_after.gif)

*Same model, same part, same 100-turn budget. Left: a plain prompt, which crashes on turn 3. Right:
after six rounds of changes to the prompt and tools. This is the part that improved most; the
[full results](#what-evolution-bought) are more mixed.*

## How the harness evolved

```mermaid
flowchart LR
    A[Harness version N<br/>prompt, playbook, tools] --> B[Agent attempts<br/>every part]
    B --> C[Score and<br/>transcripts]
    C --> D[Coding agent studies<br/>the training transcripts]
    D --> E[Harness version N+1]
    E --> A
```

The model is the same throughout (`gpt-6.1-terra`). After each round, the transcripts from five
training parts informed the next version. Four other parts were held out.

| Five training parts | Four held-out parts |
|---|---|
| ![Training parts](docs/assets/parts_train.png) | ![Held-out parts](docs/assets/parts_test.png) |

| Epoch | What evolved | Runs ending in a collision |
|---|---|---|
| 0 | Plain prompt: rules, controls, scoring | 15 of 18 |
| 1 | "Never move more than 1 m blind" | 8 of 9 |
| 2 | "Look before you move" | 4 of 9 |
| 3 | A step-by-step playbook | 1 of 9 |
| 4 | Advice on spending fewer turns looking around | 4 of 9 |
| 5 | Tools: `PROBE`, `APPROACH`, `STRIPE` | 6 of 9 |
| 6 | One more tool, `MOVE`, which stops before obstacles | **0 of 18** |

The harness moved from **rules** (1-2) to a **procedure** (3-4) to **tools** (5-6). The last step
moved work out of the prompt and into code. Every version is in [`prompts/`](prompts), so you can
diff one against the next.

## What evolution bought

![Collisions by epoch and score per part](docs/assets/results.png)

### What held up

- **Collisions went from 15 of 18 runs to 0 of 18.** Written rules helped but were fragile: asking
  for efficiency in epoch 4 brought crashes back. Putting the check inside the tool is what removed
  them.
- **The mean score on training parts rose from 0.062 to 0.098.** Most of that comes from one part,
  `interior_cross`. Without it the gain is 13%.

### What did not

- **Held-out parts: no clear improvement.** The mean went from 0.086 to 0.099, but the two seeds
  differ by more than that, and one of the four parts got worse.
- **Scores are low in absolute terms.** A perfect coat would score close to 1. The agent now
  survives, but it still leaves most of the steel bare on most parts.

### A bug I found afterwards

While cleaning up this code I found that the tools' replies never reached the model. `STRIPE`
worked out how far it had gone and why it stopped, and logged it, but the text sent to the model left
it out, even though the prompt promised it. So epochs 5 and 6 were run without that feedback.

It is fixed here, with a [regression test](tests/test_llm_agent.py). I have not re-run the experiment,
so the numbers above are from **before** the fix.

### Other caveats

- The loop is not fully automatic. This repo runs and scores each version, but the revision step
  happened in a separate coding-agent session, with a person in the loop.
- Epochs 0 and 6 have two seeds per part; the others have one.
- The epoch 6 prompt quotes a collision count that includes held-out runs, a small leak from the test
  set.
- Thinking time counts towards the score, so API latency has a small effect on it.

## The test task

Spray painting is a good stress test for a harness, because a model cannot get by on a good first
guess:

- **The agent cannot see what it is scored on.** Paint looks the same at 80 µm and at 300 µm, so it
  has to remember where it has sprayed.
- **It is blind sideways.** The camera and range finder point along the spray axis, but most strokes
  move across it.
- **Crashing is final.** Coming within 10 cm of the steel ends the run.
- **More paint is not better.** Bare steel and a double coat both count as a full miss.

### The simulator

![Droplet simulation with the gun camera on the right](docs/assets/droplets.gif)

Each time slice emits hundreds of droplet parcels with random directions and sizes. They slow down
through drag, drift with the air jet, fall under gravity, and then stick, bounce or blow away as
mist, depending on their inertia. Paint that sticks builds up as film thickness on the mesh.

It is all NumPy, with Embree ray casting through Open3D. No GPU is needed.

### Scoring

```
score = quality × time^0.25 × cost^0.25
```

**Quality** is the area-weighted match to a 150 µm film. **Time** covers robot motion and the agent's
thinking. **Cost** covers wasted paint and battery energy. Because quality multiplies everything, a
fast and cheap agent that paints nothing gets nothing.

### A reference that knows the geometry

![The scripted planner coating two crossing beams](docs/assets/planner_cross.gif)

The planner gets the exact geometry, which the agent never does. It lays strokes over every face and
routes between them with a visibility graph.

| Part | Random | Planner |
|---|---|---|
| `beam` | 0.000 | 0.257 |
| `column` | 0.000 | 0.301 |
| `joint` | 0.000 | 0.256 |
| `cross` | 0.002 | 0.231 |

*Mean of three seeds. Doing nothing scores exactly 0. The planner is simple, not optimal: it covers
about 60% of the steel and misses the insides of the flanges. These parts differ from the ones in the
LLM experiment, so the two sets of scores cannot be compared.*

## Quick start

```bash
pip install -e ".[dev]"
harness planner                # scripted reference on four procedural parts
python scripts/record_demo.py  # makes the planner GIF
pytest
```

To run a harness version with a model (needs `OPENAI_API_KEY`, and costs money):

```bash
pip install -e ".[llm]"
harness llm --model gpt-6.1-terra --prompt prompts/epoch_6.md --scenes scenes/test/*.npz
```

Or bring your own agent:

```python
from self_evolving_harness import SprayEnv

env = SprayEnv("joint")
obs = env.reset(seed=0)      # obs["image"], obs["distance_m"], obs["pose"], ...
obs, done, info = env.step({"cmd": "APPROACH", "dist": 0.45})
obs, done, info = env.step({"cmd": "STRIPE", "dir": "R", "max_m": 2})
print(obs["feedback"])       # how far the stripe went, and why it stopped
```

## Code

| Path | What it does |
|---|---|
| [`prompts/`](prompts) | Every version of the harness prompt, epoch 0 to 6 |
| [`simulator.py`](src/self_evolving_harness/simulator.py) | Droplet physics and film build-up |
| [`env.py`](src/self_evolving_harness/env.py) | Actions, tools, collisions, observations |
| [`llm_agent.py`](src/self_evolving_harness/llm_agent.py) | The model loop, with a cache-friendly rolling memory |
| [`baselines.py`](src/self_evolving_harness/baselines.py) | Null, random and planner agents |
| [`scoring.py`](src/self_evolving_harness/scoring.py) | The score, as pure functions |
| [`scenes.py`](src/self_evolving_harness/scenes.py) | Procedural steel parts |
| [`scenes/`](scenes) | The nine meshes used in the LLM experiment |
| [`results/`](results) | Per-run scores behind the tables and charts |

## Reproducibility

- This package is a rewrite of the original experiment code. All 36 recorded runs from epochs 0 and 6
  replay in it with the same ending and the same film, to within 0.001 µm
  ([`check_replay.py`](scripts/check_replay.py)).
- The nine parts from the LLM experiment are in [`scenes/`](scenes), split into `train` and `test`.
  They were cut from third-party 3D models. You can also use your own `.npz` mesh.
- The first two GIFs were rendered in Blender from the original runs. That renderer is not included.

## What I would do next

1. Evolve epoch 7 with the tool feedback fixed, with at least five seeds per part.
2. Give the agent a map of what it has already sprayed, since remembering that is its main job.
3. Run the agent and the planner on the same parts, to measure what knowing the geometry is worth.
